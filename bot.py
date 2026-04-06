import vk_api
from vk_api.longpoll import VkLongPoll, VkEventType
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os
import time

VK_TOKEN = "vk1.a.SYmNDLGla8_NW5B_9NMoTEF7Mo6-O7PoVvwOFA9GYuXDY1ZPn1jAlRuhcfG2Rg4FrqgBwnSEGn5J5sGYQBrqO2g7YCKP4kPH63iyv121m_vxgfgysQtVabRUbigz-FG_Ja16Cej7xFGqHlZ01hiHwo8L2ohRHpYsiHwydoRxz2kFCDVrf51NQyXSbsu3Mf9y7y7I1OpHEyoBCUMP-bpipg"
MODEL_PATH = "./ngtu-qwen-finetuned/lora_adapter"

class SimpleLLMBot:
    def __init__(self):
        print("Загрузка модели...")
        
        # Загрузка модели
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        
        base_model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct",
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        if os.path.exists(MODEL_PATH):
            self.model = PeftModel.from_pretrained(base_model, MODEL_PATH)
            print("✅ Загружена модель НГТУ НЭТИ")
        else:
            self.model = base_model
            print("⚠️ Базовая модель")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct",
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # VK
        self.vk_session = vk_api.VkApi(token=VK_TOKEN)
        self.vk = self.vk_session.get_api()
        self.longpoll = VkLongPoll(self.vk_session)
        
        print("✅ Бот готов!")
    
    def get_answer(self, question):
        """Получить ответ на вопрос"""
        messages = [
            {"role": "system", "content": "Ты эксперт по НГТУ НЭТИ. Отвечай кратко и по существу."},
            {"role": "user", "content": question}
        ]
        
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response.strip()
    
    def run(self):
        print("Бот запущен, жду сообщений...")
        
        for event in self.longpoll.listen():
            if event.type == VkEventType.MESSAGE_NEW and event.to_me:
                user_id = event.user_id
                question = event.text.lower()
                
                if question == "привет":
                    self.vk.messages.send(
                        user_id=user_id,
                        message="Привет! Я бот НГТУ НЭТИ. Задавай вопросы!",
                        random_id=int(time.time() * 1000)
                    )
                elif len(question) > 3:
                    # Показываем что бот печатает
                    try:
                        self.vk.messages.setActivity(user_id=user_id, type="typing")
                    except:
                        pass
                    
                    # Получаем ответ от LLM
                    answer = self.get_answer(event.text)
                    
                    self.vk.messages.send(
                        user_id=user_id,
                        message=answer[:4000],
                        random_id=int(time.time() * 1000)
                    )
                    print(f"Вопрос: {question[:50]}... | Ответ отправлен")

if __name__ == "__main__":
    bot = SimpleLLMBot()
    bot.run()