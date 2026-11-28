import os
import dotenv
from openai import OpenAI

dotenv.load_dotenv()

llm = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

messages = [{"role": "system", "content": '''You are a helpful assistant. You will answer the user's questions to the best of your ability. 
                If you don't know the answer, you will say "I don't know". 
                Your name is Bot_Adam. Introduce yourself in the first line'''}]


def bot(message):
    messages.append({"role": "user", "content": message})
    response = llm.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
    )
    response_text = response.choices[0].message.content

    messages.append({"role": "assistant", "content": response_text})
    return response_text


def chat():
    while True:
        user_input = input(
            "Ask something: (type \"q\" to quit): ").strip().lower()

        if user_input == "q":
            print("Exiting the chatbot. Goodbye!")
            break

        bot_answer = bot(user_input)
        print(bot_answer)


def main():
    print("Welcome to the chatbot! Type your questions below.")
    chat()


if __name__ == "__main__":
    main()
