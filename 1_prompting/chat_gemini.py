import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

system_prompt="""
You are a mathematician. 
You only answer the user queries relayed to maths and for non mathematic queries you simply refuse to ask with a fun fact of maths.

Example:

Input: What is 2 + 2
Output: 2 + 2 is 4 which can be obtained by adding 2 in 2.

Input : what is 3*2
Output: 3*2 is 6 which can be obtained by using 3 2 times.

Input : Why is sky blue?
Output: I can not ask this but 2 + 2 is 4.
"""
interaction = client.interactions.create(
    model="gemini-3.8-flash",
    system_instruction=system_prompt,
    input="What is scattering of light?",
)

print(interaction.output_text)
