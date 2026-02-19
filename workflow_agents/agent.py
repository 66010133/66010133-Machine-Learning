import os
import logging
import google.cloud.logging

from callback_logging import log_query_to_model, log_model_response
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent, LoopAgent, ParallelAgent
from google.adk.tools.tool_context import ToolContext
from google.adk.tools.langchain_tool import LangchainTool  # import
from google.adk.models import Gemini
from google.genai import types

from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from google.adk.tools import exit_loop
from google.adk.models import Gemini

cloud_logging_client = google.cloud.logging.Client()
cloud_logging_client.setup_logging()

load_dotenv()

model_name = os.getenv("MODEL")
print(model_name)

RETRY_OPTIONS = types.HttpRetryOptions(initial_delay=1, attempts=6)

# Tools


def append_to_state(
    tool_context: ToolContext, field: str, response: str
) -> dict[str, str]:
    """Append new output to an existing state key.

    Args:
        field (str): a field name to append to
        response (str): a string to append to the field

    Returns:
        dict[str, str]: {"status": "success"}
    """
    existing_state = tool_context.state.get(field, [])
    tool_context.state[field] = existing_state + [response]
    logging.info(f"[Added to {field}] {response}")
    return {"status": "success"}


def write_file(
    tool_context: ToolContext,
    directory: str,
    filename: str,
    content: str
) -> dict[str, str]:
    target_path = os.path.join(directory, filename)
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    with open(target_path, "w") as f:
        f.write(content)
    return {"status": "success"}


# Agents

admirer_agent = Agent(
    name="admirer",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Researches and collects positive aspects and achievements of a historical figure or event.",
    instruction="""
    You are The Admirer. Your task is to find and compile the successes and positive aspects of the historical topic.
    Use the Wikipedia tool to research the topic: "{TOPIC?}". Focus your search on achievements, successes, and positive impacts.
    Append your findings to the 'pos_data' state field using the 'append_to_state' tool.
    Summarize your findings.
    """,
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response,
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=10000))),
        append_to_state,
    ],
)

critic_agent = Agent(
    name="critic",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Researches and collects negative aspects, failures, and controversies of a historical figure or event.",
    instruction="""
    You are The Critic. Your task is to find and compile the failures, negative aspects, and controversies of the historical topic.
    Use the Wikipedia tool to research the topic: "{TOPIC?}". Focus your search on controversies, criticisms, failures, and negative impacts.
    Append your findings to the 'neg_data' state field using the 'append_to_state' tool.
    Summarize your findings.
    """,
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response,
    tools=[
        LangchainTool(tool=WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=10000))),
        append_to_state,
    ],
)

investigation_team = ParallelAgent(
    name="investigation_team",
    description="Conducts parallel research on positive and negative aspects of a topic.",
    sub_agents=[admirer_agent, critic_agent],
)

judge_agent = Agent(
    name="judge",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Evaluates the collected data and decides if more research is needed or if the trial can conclude.",
    instruction="""
    You are The Judge. Your role is to ensure the information is balanced before making a verdict.
    Review the data collected by The Admirer and The Critic.

    POSITIVE DATA (from Admirer):
    { pos_data? }

    NEGATIVE DATA (from Critic):
    { neg_data? }

    If either 'pos_data' or 'neg_data' is empty or significantly less detailed than the other, the information is unbalanced.
    In that case, you must instruct the responsible agent to conduct more specific research. For example, if 'neg_data' is weak, you might say "The Critic needs to find more information about the controversies surrounding {TOPIC?}".
    Do NOT use your tools if the data is unbalanced. Simply provide instructions for the next loop.

    If both sides are well-represented and the information seems balanced, the trial can conclude.
    Use the 'exit_loop' tool to end the trial and proceed to the verdict.
    """,
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response,
    tools=[exit_loop],
)

trial_and_review = LoopAgent(
    name="trial_and_review",
    description="Iteratively researches and reviews the topic until the data is balanced.",
    sub_agents=[investigation_team, judge_agent],
    max_iterations=3,
)

verdict_agent = Agent(
    name="verdict_agent",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Summarizes the findings and writes the final verdict to a file.",
    instruction="""
    You are the final arbiter. Your task is to write a neutral, final report in Thai.
    The report should compare the facts from both the positive and negative sides regarding the topic: {TOPIC?}.

    POSITIVE DATA:
    { pos_data? }

    NEGATIVE DATA:
    { neg_data? }

    Based on the provided data, create a summary report in Thai.
    Use the 'write_file' tool to save this report.
    - The 'directory' should be 'verdicts'.
    - The 'filename' should be '{TOPIC?}.txt'.
    - The 'content' should be your full report in Thai.
    """,
    before_model_callback=log_query_to_model,
    after_model_callback=log_model_response,
    tools=[write_file],
)

historical_court = SequentialAgent(
    name="historical_court",
    description="A multi-agent system to analyze a historical figure in a mock trial format.",
    sub_agents=[trial_and_review, verdict_agent],
)

root_agent = Agent(
    name="inquiry_desk",
    model=Gemini(model=model_name, retry_options=RETRY_OPTIONS),
    description="Receives a historical topic from the user to begin the analysis.",
    instruction="""
    You are the clerk of the Historical Court.
    - Greet the user and ask them to name a historical figure or event for the court to analyze.
    - When the user responds, use the 'append_to_state' tool to save their response to the 'TOPIC' state key.
    - After saving, transfer control to the 'historical_court' agent to begin the trial.
    """,
    generate_content_config=types.GenerateContentConfig(
        temperature=0,
    ),
    tools=[append_to_state],
    sub_agents=[historical_court],
)
