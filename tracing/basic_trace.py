import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers import ConsoleCallbackHandler

load_dotenv()

def run_traced_call():
    """
    Shows how execution tracing works in LangChain/LangSmith.
    Demonstrates tagging, metadata tracing, and fallback mocking.
    """
    print("\n=== AI Observability - Standalone Tracing Demo ===")
    
    # Check tracing status
    tracing_enabled = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    api_key_set = bool(os.getenv("LANGSMITH_API_KEY"))
    
    print(f"LangSmith Tracing Configured: {tracing_enabled and api_key_set}")
    print(f" - LANGSMITH_TRACING={os.getenv('LANGSMITH_TRACING', 'not set')}")
    print(f" - LANGSMITH_PROJECT={os.getenv('LANGSMITH_PROJECT', 'default')}")
    
    # 1. Define LLM execution logic (with API key check and graceful mock fallback)
    def invoke_model(inputs: dict) -> dict:
        prompt_text = inputs.get("prompt", "")
        print(f"\n[Run] Executing prompt: '{prompt_text}'")
        
        # Check for Google/OpenAI keys to execute actual LLM call
        if os.getenv("GEMINI_API_KEY"):
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
                res = llm.invoke(prompt_text)
                return {"response": res.content, "provider": "Google Gemini"}
            except Exception as e:
                print(f"[Run] Error calling Gemini API: {e}")
        elif os.getenv("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(model="gpt-4o-mini")
                res = llm.invoke(prompt_text)
                return {"response": res.content, "provider": "OpenAI"}
            except Exception as e:
                print(f"[Run] Error calling OpenAI API: {e}")
                
        # Dry-run Mock fallback if no API keys are available
        print("[Run] WARNING: No LLM API keys configured. Executing with a local simulated LLM response.")
        return {
            "response": f"[Simulated LLM] Here is a mock response about: '{prompt_text}'. To get real answers, configure GEMINI_API_KEY or OPENAI_API_KEY in your .env.",
            "provider": "Mock LLM Engine"
        }

    # 2. Wrap execution block as a LangChain Runnable Lambda to inherit tracing
    chain = RunnableLambda(invoke_model)
    
    # 3. Invoke the chain with trace configuration (custom run name, tags, and metadata)
    config = {
        "run_name": "Observability_Demo_Run",
        "tags": ["demo", "sandbox", "v1.0"],
        "metadata": {
            "environment": "development",
            "developer": "AI-Observability-Prod-Boilerplate"
        }
    }
    
    # If tracing isn't active online, attach the Console tracer so user sees what would be logged
    if not (tracing_enabled and api_key_set):
        print("[Telemetry] Attaching Console Callback Handler (Local tracing view)...")
        config["callbacks"] = [ConsoleCallbackHandler()]
        
    try:
        output = chain.invoke({"prompt": "Explain how LLM execution tracing helps developers."}, config=config)
        print("\n=== Result Output ===")
        print(f"Provider: {output.get('provider')}")
        print(f"Response: {output.get('response')}\n")
    except Exception as e:
        print(f"Execution failed: {e}")

if __name__ == "__main__":
    run_traced_call()
