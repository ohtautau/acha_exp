import ollama

response = ollama.chat(
    model='llama3.1:8b',
    messages=[{'role': 'user', 'content': '用中文解释量子纠缠'}]
)
print(response['message']['content'])