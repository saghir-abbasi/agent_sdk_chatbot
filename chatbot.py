import os
import chainlit as cl
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")


# Step 1: Provider
provider = AsyncOpenAI(
                  api_key = gemini_api_key,
                  base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
                  )
# Step 2: Model
model = OpenAIChatCompletionsModel(
        model = "gemini-2.0-flash",
        openai_client=provider
        )
# Step 3: config. defined at run level
config = RunConfig(
      model = model,
      model_provider = provider,
      tracing_disabled = True
      )
# Step 4: Agent
agent = Agent(
    name="Assistant",
    instructions="you are a helpful assistant who can answer the questions",
    model=model,
    )

#make the conversatio stateful by using the history
@cl.on_chat_start
async def handle_chat_start():
    cl.user_session.set("history", [])
    await cl.Message(content = "Hello! How can I assist you today?").send()
  
# chatbot function  
@cl.on_message
async def main(message: cl.Message):
    history = cl.user_session.get("history")
    history.append({"role": "user", "content": message.content})
    result = await Runner.run(
            agent,
            input = history,
            run_config=config
            )

    history.append({"role": "assistant", "content": result.final_output})
    cl.user_session.set("history", history)

    await cl.Message(content=result.final_output).send()
