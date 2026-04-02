def get_prompt(question: str, context: str) -> str:
    return f"""
        Ответь на вопрос, используя только контекст ниже.
        Если ответа нет — скажи "не найдено".
        
        Вопрос:
        {question}
        
        Контекст:
        {context}
        """
