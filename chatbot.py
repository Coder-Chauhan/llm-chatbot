import os
from urllib import response
import dotenv
from openai import OpenAI

dotenv.load_dotenv()


class Chatbot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1"
        )

        self.messages = [{"role": "system", "content": '''You are a helpful assistant. You will answer the user's questions to the best of your ability.
                If you don't know the answer, you will say "I don't know".
                Your name is Bot_Adam. Introduce yourself in the first line'''}]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def bot(self, message):
        self.messages.append({"role": "user", "content": message})
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
        )
        response_text = response.choices[0].message.content

        self.messages.append({"role": "assistant", "content": response_text})

        self.total_tokens += response.usage.total_tokens
        self.input_tokens += response.usage.prompt_tokens
        self.output_tokens += response.usage.completion_tokens
        return response_text

    def chat(self):
        while True:
            user_input = input(
                "Ask something: (type \"q\" to quit): ").strip().lower()

            if user_input == "q":
                print("Exiting the chatbot. Goodbye!")
                break

            bot_answer = self.bot(user_input)
            print(bot_answer)

    def report(self):
        for message in self.messages:
            print(message)

        print(f"Total tokens used: {self.total_tokens}")
        print(
            f"Estimated cost: ${(self.input_tokens*0.05+self.output_tokens*0.08) / 1_000_000:.4f}")


def main():
    bot = Chatbot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
