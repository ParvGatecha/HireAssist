import requests
import json
import os

# Set target URL (local dev server or Render URL)
BASE_URL = os.environ.get("API_URL", "http://localhost:8000")

def send_chat(messages):
    url = f"{BASE_URL}/chat"
    payload = {"messages": messages}
    headers = {"Content-Type": "application/json"}
    
    try:
        response = requests.post(url, json=payload, headers=headers)
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Error {response.status_code}: {response.text}")
            return None
    except Exception as e:
        print(f"Failed to connect to {url}: {e}")
        return None

def main():
    print(f"Starting interactive chat test against: {BASE_URL}")
    print("Type 'exit' or 'quit' to stop.\n")
    
    messages = []
    
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in ["exit", "quit"]:
            break
            
        messages.append({"role": "user", "content": user_input})
        
        print("\nWaiting for reply...")
        response = send_chat(messages)
        
        if response:
            reply = response["reply"]
            recs = response["recommendations"]
            eoc = response["end_of_conversation"]
            
            print(f"\nAgent:\n{reply}\n")
            
            if recs:
                print("Recommendations List (JSON Payload):")
                print(json.dumps(recs, indent=2))
                print()
                
            print(f"[end_of_conversation: {eoc}]")
            print("-" * 50)
            
            # Append agent response to history
            messages.append({"role": "assistant", "content": reply})

if __name__ == "__main__":
    main()
