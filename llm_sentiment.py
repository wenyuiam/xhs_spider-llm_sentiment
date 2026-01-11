# 读取数据
import pandas as pd
df = pd.read_csv('/home/aistudio/sample_500.csv', nrows=500).drop_duplicates(subset=['id'])
df


from langchain_openai import ChatOpenAI
import json
import re
import json

def extract_json_from_string(text):
    # 正则表达式匹配以{开头和结尾，或者以[开头和结尾的JSON字符串
    pattern = re.compile(r'\{[^{}]*\}|\[[^\[\]]*\]')
    matches = pattern.findall(text)
    
    json_objects = []
    for match in matches:
        try:
            # 尝试解析匹配到的字符串为JSON对象
            json_obj = json.loads(match)
            json_objects.append(json_obj)
        except json.JSONDecodeError:
            # 如果解析失败，跳过这个匹配
            continue
    
    return json_objects

llm = ChatOpenAI(
    model="ernie-4.5-turbo-32k",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
    api_key="***",  
    base_url="https://qianfan.baidubce.com/v2/", # llm的base_url
)

def sentiment_llm(text):
    messages = [
        (
            "system",
            """你是一名情绪分析师，你需要分析给出的情绪类型并给出评分。
            请首先将文本归为以下六种情绪类别之一：幸福（Happiness）悲伤（Sadness）厌恶（Disgust）恐惧（Fear）惊讶（Surprise）愤怒（Anger）。
            再给出该文本属于积极情绪、消极情绪或中性的情绪评分，范围在-1到1，得分越高越正向。
            以json格式返回结果，例如{"emotion": "Happiness", "score": 0.7}
            """
        ),
        ("human", text),
    ]
    ai_msg = llm.invoke(messages)
    try:
        return extract_json_from_string(ai_msg.content)[0]
    except:
        return {"emotion": None, "score": None}




import time 

l = []
for text in df['title']:
    response = sentiment_llm(text)
    l.append(response)
    time.sleep(0.7) # 避免请求频率过高
l
df_llm = pd.DataFrame(l)
pd.concat([df[['id', 'title']], df_llm], axis=1)
l = []
for text in df['title']:
    response = sentiment_llm(text)
    l.append(response)
    time.sleep(0.7) # 避免请求频率过高
l
df_llm = pd.DataFrame(l)
pd.concat([df[['id', 'title']], df_llm], axis=1)

pd.concat([df[['id', 'title']], df_llm], axis=1).to_csv('llm_sentiment_results.csv', index=False)