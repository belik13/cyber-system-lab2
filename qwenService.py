import requests
import json
import time
from typing import Dict, List
from datetime import datetime


def send_prompt_to_ollama(prompt: str, model: str = "qwen2.5:0.5b", 
                         base_url: str = "http://localhost:11434") -> Dict:
    """
    Отправляет запрос к Ollama API и получает ответ от модели.
    
    Args:
        prompt (str): Текстовый запрос для LLM
        model (str): Название модели в Ollama (по умолчанию "qwen2.5:0.5b")
        base_url (str): Базовый URL Ollama сервера (по умолчанию "http://localhost:11434")
    
    Returns:
        Dict: Словарь с ответом от API, содержащий сгенерированный текст
    
    Raises:
        requests.exceptions.RequestException: При проблемах с соединением
        KeyError: При некорректном формате ответа от API
    """
    
    # Формируем endpoint для генерации
    endpoint = f"{base_url}/api/generate"
    
    # Параметры запроса
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,  
        "options": {
            "temperature": 0.7,  
            "max_tokens": 150    
        }
    }
    
    # Отправляем POST запрос
    try:
        response = requests.post(endpoint, json=payload, timeout=30)
        response.raise_for_status()  # Проверка на HTTP ошибки
        
        # Парсим ответ
        result = response.json()
        return {
            "success": True,
            "response": result.get("response", ""),
            "model": model,
            "timestamp": datetime.now().isoformat()
        }
        
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "error": "Timeout при обращении к Ollama",
            "response": ""
        }
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "error": "Не удалось подключиться к Ollama серверу",
            "response": ""
        }
    except json.JSONDecodeError:
        return {
            "success": False,
            "error": "Некорректный JSON в ответе от сервера",
            "response": ""
        }


def test_connection(base_url: str = "http://localhost:11434") -> bool:
    """
    Проверяет доступность Ollama сервера.
    
    Args:
        base_url (str): Базовый URL Ollama сервера
    
    Returns:
        bool: True если сервер доступен, False в противном случае
    """
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        return response.status_code == 200
    except:
        return False


def run_inference_batch(prompts: List[str], 
                       model: str = "qwen2.5:0.5b",
                       base_url: str = "http://localhost:11434") -> List[Dict]:
    """
    Выполняет batch-инференс для списка запросов.
    
    Args:
        prompts (List[str]): Список текстовых запросов
        model (str): Название модели
        base_url (str): URL Ollama сервера
    
    Returns:
        List[Dict]: Список результатов инференса, где каждый элемент содержит
                   промпт и соответствующий ответ модели
    """
    results = []
    
    for i, prompt in enumerate(prompts, 1):
        print(f"Обработка запроса {i}/{len(prompts)}: {prompt[:50]}...")
        
        result = send_prompt_to_ollama(prompt, model, base_url)
        
        results.append({
            "id": i,
            "prompt": prompt,
            "response": result.get("response", "Ошибка получения ответа"),
            "success": result.get("success", False),
            "error": result.get("error", None)
        })
        
        if i < len(prompts):
            time.sleep(1)
    
    return results


def generate_report(results: List[Dict], filename: str = "inference_report.md"):
    """
    Генерирует отчет в формате Markdown с результатами инференса.
    
    Args:
        results (List[Dict]): Результаты инференса
        filename (str): Имя файла для сохранения отчета
    """
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("# Отчет инференса Qwen2.5:0.5B\n\n")
        f.write(f"Дата и время выполнения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        
        successful = sum(1 for r in results if r['success'])
        f.write(f"Всего запросов: {len(results)}\n")
        f.write(f"Успешно выполнено: {successful}\n")
        f.write(f"С ошибками: {len(results) - successful}\n\n")
        f.write("---\n\n")
        
        f.write("## Результаты инференса\n\n")
        f.write("| № | Запрос к LLM | Ответ LLM |\n")
        f.write("|---|--------------|----------|\n")
        
        for r in results:
            prompt_text = r['prompt'].replace('\n', ' ').replace('|', '\\|')
            response_text = r['response'].replace('\n', ' ').replace('|', '\\|')
            
            if len(prompt_text) > 100:
                prompt_text = prompt_text[:97] + "..."
            if len(response_text) > 200:
                response_text = response_text[:197] + "..."
                
            f.write(f"| {r['id']} | {prompt_text} | {response_text} |\n")
    
    print(f"Отчет сохранен в файл: {filename}")


def main():
    """
    Основная функция для выполнения лабораторной работы.
    Выполняет 10 произвольных запросов к LLM и генерирует отчет.
    """
    
    print("Проверка соединения с Ollama сервером...")
    if not test_connection():
        print("Ошибка: Ollama сервер недоступен. Убедитесь, что сервер запущен (ollama serve)")
        return
    
    print("Ollama сервер доступен\n")
    
    prompts = [
        "Объясни, что такое нейронные сети простыми словами",
        "Напиши короткое стихотворение о весне",
        "Какие планеты входят в Солнечную систему?",
        "Что такое искусственный интеллект?",
        "Расскажи о пользе чтения книг",
        "Как работает блокчейн?",
        "Назови 5 самых высоких гор в мире",
        "Что такое квантовые вычисления?",
        "Опиши процесс фотосинтеза",
        "Какие преимущества у электромобилей?"
    ]
    
    print(f"Запуск инференса для {len(prompts)} запросов...\n")
    results = run_inference_batch(prompts)
    
    generate_report(results)
    
    # Выводим статистику
    successful = sum(1 for r in results if r['success'])
    print(f"\nИнференс завершен!")
    print(f"Успешно: {successful}/{len(prompts)}")
    
    print("\nПримеры результатов:")
    for r in results[:3]: 
        print(f"\nЗапрос: {r['prompt'][:50]}...")
        print(f"Ответ: {r['response'][:100]}...")


if __name__ == "__main__":
    main()