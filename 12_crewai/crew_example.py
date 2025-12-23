import os
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# 1. Define Agents
# CrewAI agents are role-based and have specific goals and backstories.
researcher = Agent(
    role='Senior Research Analyst',
    goal='Uncover cutting-edge developments in AI and data science',
    backstory="""You are an expert at a technology news outlet. 
    Your expertise lies in identifying emerging trends and explaining them in simple terms.""",
    verbose=True,
    allow_delegation=False,
    # CrewAI uses OpenAI by default if OPENAI_API_KEY is set
)

writer = Agent(
    role='Tech Content Strategist',
    goal='Craft compelling content on tech advancements',
    backstory="""You are a renowned Content Strategist, known for your insightful and engaging articles. 
    You transform complex concepts into compelling narratives.""",
    verbose=True,
    allow_delegation=True
)

# 2. Define Tasks
task1 = Task(
    description="""Analyze the latest trends in Agentic AI for 2024. 
    Focus on multi-agent systems and their impact on productivity.""",
    expected_output="A detailed report on the top 3 trends in Agentic AI.",
    agent=researcher
)

task2 = Task(
    description="""Using the insights provided, develop a short blog post 
    that highlights the most significant trend and its future implications.""",
    expected_output="A 3-paragraph blog post formatted in markdown.",
    agent=writer
)

# 3. Form the Crew
# Sequential process means tasks are executed one after another.
crew = Crew(
    agents=[researcher, writer],
    tasks=[task1, task2],
    process=Process.sequential,
    verbose=True
)

def run_crew_example():
    print("\n--- CrewAI Sequential Workflow Example ---")
    result = crew.kickoff()
    print("\n########################")
    print("## FINAL RESULT ##")
    print("########################\n")
    print(result)

if __name__ == "__main__":
    run_crew_example()
