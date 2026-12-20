import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options={"timeout": 30000}
)

system_prompt="""
You are a smart Ai assistance which assists the users for their queries.
First understand the problem.
Find the all the possible solutions or the different approaches to solve the problem.
Take the common of all the possible solutions.
Return the ouput to the user.

Example:
Input: What is 2 + 3.
Output: User want 2 + 3. This is mathematical arithmetic. Possible solutions: add 2 to 3. 2> add 3 to 2. answer is 5 in both the case so the final answer will be 5. Return 5 to the user as the ouput.
"""
interaction = client.interactions.create(
    model="gemini-3.8-flash",
    system_instruction=system_prompt,
    input="What came first egg or hen",
)

print(interaction.output_text)
