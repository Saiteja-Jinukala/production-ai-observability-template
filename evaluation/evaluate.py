import os
from langsmith import Client
from langsmith.evaluation import evaluate
from dotenv import load_dotenv

load_dotenv()

def run_evaluation():
    """
    Runnable evaluation script showcasing how to create datasets programmatically
    and run evaluators on LangSmith.
    """
    # 1. Check if LangSmith API key is set
    if not os.getenv("LANGSMITH_API_KEY"):
        print("\n[Evaluation] WARNING: LANGSMITH_API_KEY is not set in environment.")
        print("[Evaluation] Please configure it in your .env file to view results on the LangSmith dashboard.")
        print("[Evaluation] Running in mock/dry-run mode...\n")
        
    client = Client()
    dataset_name = "AI-Observability-Sample-Dataset"

    # 2. Check and programmatically create dataset if it doesn't exist
    try:
        if not client.has_dataset(dataset_name=dataset_name):
            print(f"[Evaluation] Creating dataset '{dataset_name}'...")
            dataset = client.create_dataset(
                dataset_name=dataset_name, 
                description="Sample Q&A pairs for evaluating AI Observability codebase."
            )
            client.create_examples(
                inputs=[
                    {"query": "What is post-deployment engineering?"},
                    {"query": "Why do we need LLM tracing?"},
                ],
                outputs=[
                    {"answer": "Managing, monitoring, evaluating, and debugging LLMs after they are deployed."},
                    {"answer": "To understand execution flows, debug failures, track token usage, and measure latency."},
                ],
                dataset_id=dataset.id
            )
            print("[Evaluation] Dataset created successfully.")
        else:
            print(f"[Evaluation] Dataset '{dataset_name}' already exists. Reusing it.")
    except Exception as e:
        print(f"[Evaluation] Could not query/create dataset online: {e}")
        print("[Evaluation] Skipping remote dataset verification.")

    # 3. Define the target function (the system under test)
    def target_agent(inputs: dict) -> dict:
        query = inputs["query"]
        # Simulates the LLM/Agent execution
        if "post-deployment" in query.lower():
            return {"output": "Post-deployment engineering involves managing, tracing, and monitoring LLMs in production."}
        elif "tracing" in query.lower():
            return {"output": "LLM tracing helps developers debug execution paths, visualize prompt graphs, and audit calls."}
        return {"output": "Observability helps manage production systems."}

    # 4. Define custom evaluation criteria
    def keyword_evaluator(run, example) -> dict:
        prediction = run.outputs.get("output", "")
        
        # Simple exact keyword matching score to evaluate relevancy
        keywords = ["monitoring", "tracing", "debugging", "observability", "manage", "production"]
        matched = [kw for kw in keywords if kw in prediction.lower()]
        score = len(matched) / len(keywords)
        
        return {
            "key": "keyword_coverage",
            "score": round(score, 2),
            "comment": f"Matched keywords: {', '.join(matched) if matched else 'none'}"
        }

    # 5. Run the evaluation using LangSmith
    print(f"[Evaluation] Starting evaluation run against dataset '{dataset_name}'...")
    try:
        results = evaluate(
            target_agent,
            data=dataset_name,
            evaluators=[keyword_evaluator],
            experiment_prefix="agent-base-eval"
        )
        print(f"[Evaluation] Success! View the results in the LangSmith UI.")
    except Exception as e:
        print(f"[Evaluation] Could not run evaluation online: {e}")
        print("[Evaluation] Run evaluation offline/locally by providing valid LangSmith credentials.")

if __name__ == "__main__":
    run_evaluation()
