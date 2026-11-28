from transformers import AutoTokenizer
from openai import OpenAI
import dotenv
import os
from urllib import response
import time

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
            stream=True,)
        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content

            if delta:
                print(delta, end="", flush=True)
                response_text += delta
                time.sleep(0.05)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()

        self.messages.append({"role": "assistant", "content": response_text})

        return response_text

    def chat(self):

        encoding = AutoTokenizer.from_pretrained(
            "meta-llama/Meta-Llama-3-8B-Instruct")
        while True:
            user_input = input(
                "Ask something: (type \"q\" to quit): ").strip().lower()

            if user_input == "q":
                print("Exiting the chatbot. Goodbye!")
                break

            token_count = len(encoding.encode(user_input))
            print(token_count)
            if token_count > 10:
                print("Your prompt exceeded the token limit")
                continue
            if self.total_tokens > 300:
                print("Unfortunately, you have exceeded the total token limit for this session. Please start a new session to continue.")
                break
            self.bot(user_input)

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
