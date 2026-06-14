import os
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

class PromptManager:
    """
    Manager class for working with LangSmith Prompt Hub.
    Provides local fallback template compatibility in case of API outages or offline development.
    """
    def __init__(self, fallback_template: str = "Tell me a brief {style} joke about {topic}."):
        self.fallback_template = fallback_template
        self.client = None
        if os.getenv("LANGSMITH_API_KEY"):
            try:
                self.client = Client()
            except Exception as e:
                print(f"[PromptManager] Warning: Failed to initialize LangSmith Client: {e}")

    def get_prompt(self, hub_name: str) -> ChatPromptTemplate:
        """
        Pull prompt template from LangSmith Prompt Hub. 
        If client isn't available or fails, falls back to the default fallback template.
        """
        if self.client:
            try:
                print(f"[PromptManager] Pulling prompt '{hub_name}' from LangSmith Hub...")
                prompt = self.client.pull_prompt(hub_name)
                return prompt
            except Exception as e:
                print(f"[PromptManager] Warning: Could not pull prompt '{hub_name}' from LangSmith Hub: {e}")
                print("[PromptManager] Using local fallback prompt template.")
        else:
            print("[PromptManager] LANGSMITH_API_KEY not set. Using local fallback prompt template.")
            
        return ChatPromptTemplate.from_template(self.fallback_template)

    def push_prompt(self, hub_name: str, template_string: str) -> str:
        """
        Pushes a new prompt template to LangSmith Hub.
        """
        if not self.client:
            raise ValueError("LANGSMITH_API_KEY must be set to push prompts to Hub.")
        
        prompt = ChatPromptTemplate.from_template(template_string)
        url = self.client.push_prompt(hub_name, object=prompt)
        print(f"[PromptManager] Successfully pushed prompt! View it at: {url}")
        return url

if __name__ == "__main__":
    print("Testing PromptManager...")
    manager = PromptManager()
    prompt = manager.get_prompt("gemini-joke-generator")
    print(f"Loaded Prompt Template:\n{prompt}")
