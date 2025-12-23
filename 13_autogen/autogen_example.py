import asyncio
import os
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load environment variables
load_dotenv()

async def run_autogen_example():
    print("\n--- Modern AutoGen (0.4+) Example ---")
    
    # 1. Configure the LLM Client
    client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    # 2. Create Agents
    # In the new API, agents are more modular.
    assistant = AssistantAgent(
        name="assistant",
        model_client=client,
        system_message="You are a helpful AI assistant. Solve the user's problem step-by-step."
    )

    # 3. Create a Team
    # RoundRobinGroupChat is a simple team where agents take turns.
    # For a single agent, we can still use a team or just run the agent.
    team = RoundRobinGroupChat([assistant], max_turns=2)

    # 4. Run the conversation
    # We use Console to display the interaction nicely.
    await Console(team.run_stream(task="Write a Python script to calculate the first 5 Fibonacci numbers."))

if __name__ == "__main__":
    asyncio.run(run_autogen_example())
