import torch
import json
import os
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

print("=" * 60)
print("🔍 ПРОВЕРКА CUDA ДЛЯ ОБУЧЕНИЯ МОДЕЛИ НГТУ НЭТИ:")
print("=" * 60)

if torch.cuda.is_available():
    print(f"✅ CUDA доступна! GPU: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    torch.cuda.empty_cache()
else:
    print("❌ CUDA НЕ доступна. Обучение будет на CPU (медленно)")
    print("   Установите драйверы NVIDIA и переустановите PyTorch с CUDA")

# ============================================
# НАСТРОЙКИ ДЛЯ МОДЕЛИ НГТУ НЭТИ
# ============================================
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
OUTPUT_DIR = "./ngtu-qwen-finetuned"
DATA_PATH = "./ngtu_data.jsonl"  # Наш файл с данными по НГТУ

# Параметры LoRA для лучшего запоминания информации
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1

# Параметры обучения
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 2e-4  # Чуть ниже для стабильности
NUM_EPOCHS = 10  # Больше эпох для запоминания фактов
MAX_LENGTH = 512  # Оптимально для Q&A

# ============================================
# ФУНКЦИИ ДЛЯ РАБОТЫ С ДАННЫМИ
# ============================================

def load_ngtu_data(file_path):
    """Загрузка данных по НГТУ НЭТИ"""
    if not os.path.exists(file_path):
        print(f"\n❌ Файл {file_path} не найден!")
        print("📝 Создайте файл ngtu_data.jsonl с вопросами и ответами о НГТУ НЭТИ")
        print("\nПример формата:")
        print('{"messages": [{"role": "user", "content": "Вопрос"}, {"role": "assistant", "content": "Ответ"}]}')
        return None
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                if "messages" in item and len(item["messages"]) >= 2:
                    data.append(item)
            except json.JSONDecodeError as e:
                print(f"⚠️ Ошибка в строке {line_num}: {e}")
                continue
    
    print(f"\n📊 Загружено {len(data)} диалогов о НГТУ НЭТИ")
    return Dataset.from_list(data) if data else None

def format_ngtu_conversation(example):
    """Форматирование диалогов о НГТУ НЭТИ"""
    messages = example["messages"]
    
    # Добавляем системный промпт об экспертизе по НГТУ НЭТИ
    if not messages or messages[0]["role"] != "system":
        system_msg = {
            "role": "system", 
            "content": "Ты — эксперт по Новосибирскому государственному техническому университету (НГТУ НЭТИ). Отвечай точно, информативно и по существу, основываясь на актуальной информации об университете."
        }
        messages = [system_msg] + messages
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    return {"text": text}

# ============================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================
print("\n" + "=" * 60)
print("🔧 ЗАГРУЗКА МОДЕЛИ")
print("=" * 60)

# 4-битная квантизация для экономии памяти
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print(f"Загрузка модели {MODEL_NAME}...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config if torch.cuda.is_available() else None,
    device_map="auto" if torch.cuda.is_available() else None,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

if torch.cuda.is_available():
    print(f"✅ Модель загружена на GPU. VRAM: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
else:
    print("⚠️ Модель загружена на CPU (будет медленно)")

# ============================================
# ЗАГРУЗКА ДАННЫХ
# ============================================
print("\n" + "=" * 60)
print("📊 ЗАГРУЗКА ДАННЫХ ПО НГТУ НЭТИ")
print("=" * 60)

dataset = load_ngtu_data(DATA_PATH)
if dataset is None:
    print("\n❌ Нет данных для обучения. Завершение.")
    exit(1)

# Разделяем на train и val (80/20)
split_dataset = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = split_dataset["train"]
val_dataset = split_dataset["test"]

print(f"✅ Train: {len(train_dataset)} примеров")
print(f"✅ Validation: {len(val_dataset)} примеров")

# ============================================
# ФОРМАТИРОВАНИЕ
# ============================================
print("\n" + "=" * 60)
print("📝 ФОРМАТИРОВАНИЕ ДАННЫХ")
print("=" * 60)

train_dataset = train_dataset.map(format_ngtu_conversation, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(format_ngtu_conversation, remove_columns=val_dataset.column_names)

# ============================================
# ТОКЕНИЗАЦИЯ
# ============================================
print("\n🔤 ТОКЕНИЗАЦИЯ...")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False,
        max_length=MAX_LENGTH,
    )

tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_val = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ============================================
# НАСТРОЙКА LORA
# ============================================
print("\n" + "=" * 60)
print("🔧 НАСТРОЙКА LORA")
print("=" * 60)

if torch.cuda.is_available():
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()

peft_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, peft_config)
print(f"📊 Trainable parameters: {model.num_parameters(only_trainable=True):,}")

# ============================================
# НАСТРОЙКА ОБУЧЕНИЯ
# ============================================
print("\n" + "=" * 60)
print("🏋️ НАСТРОЙКА ОБУЧЕНИЯ")
print("=" * 60)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    learning_rate=LEARNING_RATE,
    num_train_epochs=NUM_EPOCHS,
    logging_steps=5,
    save_steps=20,
    save_total_limit=2,
    evaluation_strategy="steps",
    eval_steps=20,
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
    fp16=torch.cuda.is_available(),
    report_to="none",
    optim="adamw_torch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=data_collator,
    tokenizer=tokenizer,
)

print("✅ Trainer настроен")
print(f"   Эпох: {NUM_EPOCHS}")
print(f"   Шагов: {len(tokenized_train) // (BATCH_SIZE * GRADIENT_ACCUMULATION) * NUM_EPOCHS}")

# ============================================
# ЗАПУСК ОБУЧЕНИЯ
# ============================================
print("\n" + "=" * 60)
print("🎯 НАЧАЛО ОБУЧЕНИЯ МОДЕЛИ ПО НГТУ НЭТИ!")
print("=" * 60)

try:
    trainer.train()
    
    # Сохраняем модель
    print("\n💾 Сохранение модели...")
    os.makedirs(f"{OUTPUT_DIR}/lora_adapter", exist_ok=True)
    model.save_pretrained(f"{OUTPUT_DIR}/lora_adapter")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/lora_adapter")
    
    print(f"\n✅ Модель успешно сохранена в {OUTPUT_DIR}/lora_adapter")
    print("\n📊 Статистика обучения:")
    print(f"   - Всего эпох: {NUM_EPOCHS}")
    print(f"   - Размер датасета: {len(train_dataset)} примеров")
    print(f"   - Финальная loss: {trainer.state.log_history[-2].get('loss', 'N/A')}")
    
except Exception as e:
    print(f"\n❌ Ошибка при обучении: {e}")
    import traceback
    traceback.print_exc()

print("\n✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
print("=" * 60)