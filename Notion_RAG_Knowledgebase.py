import os
from dotenv import load_dotenv
from notion_client import Client
from agno.agent import Agent
from agno.models.openai import OpenAIChat

load_dotenv()

NOTION_TOKEN = os.getenv("NOTION_TOKEN")
DATABASE_ID = os.getenv("DATABASE_ID")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not NOTION_TOKEN:
    raise ValueError(" NOTION_TOKEN missing in .env")
if not DATABASE_ID:
    raise ValueError(" DATABASE_ID missing in .env")
if not OPENAI_API_KEY:
    raise ValueError(" OPENAI_API_KEY missing in .env")

notion = Client(auth=NOTION_TOKEN)

def return_knowledge_base(query, num_documents=None):
    try:
        results = notion.databases.query(database_id=DATABASE_ID)
        matching_documents = []
        query_words = set(query.lower().split())

        for page in results["results"]:
            q_data = page["properties"]["question"]["title"]
            question = q_data[0]["plain_text"] if q_data else ""

            a_data = page["properties"]["answer"]["rich_text"]
            answer = a_data[0]["plain_text"] if a_data else ""

            q_words = set(question.lower().split())
            a_words = set(answer.lower().split())
            all_words = q_words | a_words
            matches = len(query_words & all_words)
            match_ratio = matches / len(query_words) if query_words else 0

            if match_ratio >= 0.6:
               
                department_data = page["properties"].get("department", {}).get("select")
                department = department_data["name"] if department_data else "Unknown"

                tags_data = page["properties"].get("tags", {}).get("multi_select", [])
                tags = [t["name"] for t in tags_data] if tags_data else []

                content = f"Q: {question}\nA: {answer}"
                if tags:
                    content += f"\nTags: {', '.join(tags)}"

                matching_documents.append({
                    "content": content,
                    "meta_data": {
                        "source": "Company Knowledge Base",
                        "department": department,
                        "tags": tags,
                        "match_score": match_ratio,
                    },
                })

        matching_documents.sort(key=lambda x: x["meta_data"]["match_score"], reverse=True)
        print(f" Found {len(matching_documents)} matching documents")
        return matching_documents[:num_documents] if num_documents else matching_documents

    except Exception as e:
        print(f" Error: {e}")
        return [{"content": f"Error: {str(e)}", "meta_data": {"source": "Error"}}]

agent = Agent(
    model=OpenAIChat(id="gpt-4o-mini", api_key=OPENAI_API_KEY),
    knowledge=None,
    search_knowledge=False
)

if __name__ == "__main__":
    user_prompt = input("Enter Your Prompt: ")
    kb_results = return_knowledge_base(user_prompt)

    if kb_results and "No matching entry" not in kb_results[0]["content"]:
        kb_context = "\n\n".join([doc["content"] for doc in kb_results])
        print("\n Knowledge Base Results:")
        print(kb_context)
        print("-----\n")

        final_prompt = (
            f"You are a helpful assistant. Use the following knowledge base to answer.\n\n"
            f"Knowledge base:\n{kb_context}\n\n"
            f"User question: {user_prompt}\n"
            f"Answer clearly and based ONLY on the knowledge base above."
        )
    else:
        final_prompt = user_prompt

    agent.print_response(final_prompt)
