from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableParallel,RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

parser = StrOutputParser()

class Feedback(BaseModel):

    sentiment: Literal['positive','negative'] = Field(description='Give the sentiment of the feedback')

parser2 = PydanticOutputParser(pydantic_object=Feedback)  

prompt1 = PromptTemplate(
    template="Classify the sentiment of the following feedback into positive or negative \n {feedback} \n {format_instruction}",
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)


classifier_chain  = prompt1| model |parser2
# print(classifier_chain.invoke({'feedback':"The product quality is excellent and I'm very satisfied with my purchase!"}))


prompt2 = PromptTemplate(
    template="Write an appropriate short and happy response to this positive feedback \n {feedback} ",
    input_variables=['feedback']
    )

prompt3 = PromptTemplate(
    template="Write an appropriate short and sorry response to this negative feedback \n {feedback} ",
    input_variables=['feedback']
    )

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive', prompt2 | model | parser),   #lambda function is used to check the condition , aur "x.sentiment" feedback sentiment output hai (sentiment='positive') , toh ye condition check karta hai aur agar sahi hai toh aage ki likhi chain ko execute karta hai
    (lambda x:x.sentiment == 'negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment")  #mughe nhi pata yaha pe runnablelambda kyu use kiya hai aur iska kaam kya hai
)

#runnable branch se ham conditional execution kar sakte hai based on the output of previous chain , aur runnableparallel se ham multiple chains ko parallelly execute kar sakte hai

chain = classifier_chain | branch_chain

print(chain.invoke({'feedback':"The product quality is excellent and I'm very satisfied with my purchase!"}))

# chain.get_graph().print_ascii()




# python E.LANGCHAIN-CHAINS/4.conditional_chains.py