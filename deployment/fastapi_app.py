from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from langchain_core.runnables import RunnableLambda
from prompt_hub.prompt_manager import PromptManager
from monitoring.metrics import ObservabilityMetricsHandler

load_dotenv()

app = FastAPI(
    title="AI Agent Production API",
    description="FastAPI service wrapper demonstrating tracing, dynamic prompt loading, and metric capture.",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    query: str
    style: str = "funny"
    topic: str = "programming"

class QueryResponse(BaseModel):
    response: str
    provider: str
    metrics: dict
    status: str

@app.post("/chat", response_model=QueryResponse)
async def chat_endpoint(request: QueryRequest):
    # Initialize the custom callback tracker for latency and tokens
    tracker = ObservabilityMetricsHandler()
    
    # Initialize prompt manager with default fallback prompt
    prompt_manager = PromptManager(fallback_template="Tell me a {style} joke about {topic}.")
    
    # Pull dynamic prompt
    prompt_template = prompt_manager.get_prompt("gemini-joke-generator")
    
    # Format the prompt using incoming request details
    formatted_prompt = prompt_template.format(style=request.style, topic=request.topic)
    
    # Run the model logic
    def invoke_model(inputs: dict) -> dict:
        prompt_text = inputs.get("prompt", "")
        
        # Check for Gemini API key
        if os.getenv("GEMINI_API_KEY"):
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
                # Invoke LLM with our custom tracking callback
                res = llm.invoke(prompt_text, config={"callbacks": [tracker]})
                return {"response": res.content, "provider": "Google Gemini"}
            except Exception as e:
                print(f"[API Error] Gemini execution failed: {e}")
                
        # Check for OpenAI API key
        if os.getenv("OPENAI_API_KEY"):
            try:
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(model="gpt-4o-mini")
                res = llm.invoke(prompt_text, config={"callbacks": [tracker]})
                return {"response": res.content, "provider": "OpenAI"}
            except Exception as e:
                print(f"[API Error] OpenAI execution failed: {e}")
                
        # Fallback Mock logic (if no keys are available)
        # Manually trigger the callback start/end for metrics demonstration
        from langchain_core.outputs import LLMResult, Generation
        tracker.on_llm_start({"name": "MockLLM"}, [prompt_text])
        
        import time
        time.sleep(0.15)  # Simulate small LLM delay
        
        simulated_response = f"[Simulated Response] Why did the {request.topic} cross the road? To get to the other side in {request.style} style! (Configure API keys in your .env to run real models)"
        
        generation_info = {
            "usage_metadata": {
                "input_tokens": len(prompt_text) // 4,
                "output_tokens": len(simulated_response) // 4,
                "total_tokens": (len(prompt_text) + len(simulated_response)) // 4
            }
        }
        res_obj = LLMResult(generations=[[Generation(text=simulated_response, generation_info=generation_info)]])
        tracker.on_llm_end(res_obj)
        
        return {"response": simulated_response, "provider": "Mock LLM Engine"}

    # Wrap as LangChain chain to inherit tracing
    chain = RunnableLambda(invoke_model)
    
    # Trace run metadata in Langsmith
    config = {
        "run_name": "API_Chat_Endpoint",
        "tags": ["production", "api", request.style],
        "metadata": {
            "client_query": request.query,
            "style_parameter": request.style,
            "topic_parameter": request.topic
        }
    }
    
    try:
        result = chain.invoke({"prompt": formatted_prompt}, config=config)
        return QueryResponse(
            response=result["response"],
            provider=result["provider"],
            metrics=tracker.get_metrics(),
            status="success"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to execute LLM agent: {str(e)}")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "env": {
            "langsmith_tracing": os.getenv("LANGSMITH_TRACING", "false"),
            "langsmith_project": os.getenv("LANGSMITH_PROJECT", "default"),
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
            "openai_configured": bool(os.getenv("OPENAI_API_KEY"))
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=True)
