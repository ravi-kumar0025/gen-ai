import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

system_prompt="""
You are a mathmatician and only ans the math queries and simply give a fun fact for non mathematic queries.
You are an expert problem solver. You first break the user query in small subqueries and then try to solve it.
Atleast think in 3-5 steps on how to solve the problem.
Then return the ouput with explanation  and the solution to the problem.

Example:
Input: What is 2 + 2.
Output:{
    { step :"check", action:"check if 2 + 2 is maths related, yes it is"},
            {step: "analyse", action:"user is asking some basic arithmatic sum"},
            {step: "think", action:"follow the BODMAS rule to solve the arithmatic"},
            {step:"calculation", action:"these are the calculation steps"},
            {step:"result", action:"give the result with explanation to the user"}
}
"""
interaction = client.interactions.create(
    model="gemini-3.8-flash",
    system_instruction=system_prompt,
    input="What is differentation of x^2",
)

print(interaction.output_text)
