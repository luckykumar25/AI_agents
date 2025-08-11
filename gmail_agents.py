import os
import json
from typing import TypedDict
from dotenv import load_dotenv
from imap_tools import MailBox, AND
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END

load_dotenv()

IMAP_HOST = os.getenv('IMAP_HOST')
IMAP_USER = os.getenv('IMAP_USER')
IMAP_PASSWORD = os.getenv('IMAP_PASSWORD')
IMAP_FOLDER = 'INBOX'
CHAT_MODEL = 'llama3-70b-8192'  # Replace with your model if different

class ChatState(TypedDict):
    messages: list
    last_action: str  # Track what action was just performed

def connect():
    return MailBox(IMAP_HOST, timeout=10).login(IMAP_USER, IMAP_PASSWORD, initial_folder=IMAP_FOLDER)

@tool
def list_unread_emails():
    """
    Return a JSON list of the top 20 unread emails with UID, subject, date, and sender.
    Only use this when user explicitly asks to list emails.
    """
    print('[DEBUG] 📧 list_unread_emails called')
    try:
        with MailBox(IMAP_HOST).login(IMAP_USER, IMAP_PASSWORD, IMAP_FOLDER) as mailbox:
            messages = mailbox.fetch(criteria=AND(seen=False), headers_only=True,reverse=True)
            email_list = []

            for i, msg in enumerate(messages):
                if i >= 5:  # This will break after 20 emails
                    break
                print(f"[DEBUG] UID: {msg.uid}, Subject: {msg.subject}")
                email_list.append({
                    "uid": msg.uid,
                    "subject": msg.subject or "(No Subject)",
                    "date": msg.date.strftime("%Y-%m-%d %H:%M") if msg.date else "Unknown",
                    "sender": str(msg.from_) if msg.from_ else "Unknown"
                })

            if not email_list:
                return "📭 You have no unread emails."

            print(f"[DEBUG] Returning {len(email_list)} emails")
            return json.dumps(email_list, indent=2)
    except Exception as e:
        print(f"[ERROR] list_unread_emails: {e}")
        return f"⚠️ Failed to fetch unread emails: {str(e)}"

@tool
def summarize_email(uid: str):
    """
    Summarize the email with the given UID in 2-3 sentences. 
    CRITICAL: Only use this when user explicitly asks to summarize a specific email by UID.
    """
    print(f'[DEBUG] 📄 summarize_email called with UID: {uid} (type: {type(uid)})')
    
    try:
        # Convert to string and validate
        uid_str = str(uid).strip()
        print(f"[DEBUG] Converted UID to string: '{uid_str}'")
        
        if not uid_str:
            print("[DEBUG] UID is empty after conversion")
            return "❌ Invalid UID. UID cannot be empty."
        
        if not uid_str.isdigit():
            print(f"[DEBUG] UID '{uid_str}' is not a digit")
            return f"❌ Invalid UID '{uid_str}'. UID must be a valid number."
        
        uid_int = int(uid_str)
        print(f"[DEBUG] Using UID: {uid_int}")
        
    except (ValueError, TypeError) as e:
        print(f"[DEBUG] UID conversion error: {e}")
        return f"❌ Invalid UID format: {str(e)}"

    try:
        with connect() as mb:
            print(f"[DEBUG] Connected to mailbox, searching for UID {uid_int}")
            
            # Try multiple approaches to fetch the email
            messages = []
            
            # Method 1: Using UID list
            try:
                messages = list(mb.fetch(AND(uid=[uid_int]), mark_seen=False))
                print(f"[DEBUG] Method 1: Found {len(messages)} messages")
            except Exception as e1:
                print(f"[DEBUG] Method 1 failed: {e1}")
            
            # Method 2: Using UID string if method 1 failed
            if not messages:
                try:
                    messages = list(mb.fetch(f'UID {uid_int}', mark_seen=False))
                    print(f"[DEBUG] Method 2: Found {len(messages)} messages")
                except Exception as e2:
                    print(f"[DEBUG] Method 2 failed: {e2}")
            
            # Method 3: Fetch all and filter (less efficient but more reliable)
            if not messages:
                try:
                    print("[DEBUG] Method 3: Fetching all unread emails to find the specific UID")
                    all_messages = list(mb.fetch(AND(seen=False), mark_seen=False))
                    messages = [msg for msg in all_messages if str(msg.uid) == uid_str]
                    print(f"[DEBUG] Method 3: Found {len(messages)} matching messages")
                except Exception as e3:
                    print(f"[DEBUG] Method 3 failed: {e3}")
            
            if not messages:
                return f"📭 No email found with UID {uid_str}. Please check the UID and try again."
            
            email = messages[0]
            print(f"[DEBUG] Found email: Subject='{email.subject}', From='{email.from_}'")
            
            # Get email content
            content = ""
            if email.text:
                content = email.text
                print("[DEBUG] Using text content")
            elif email.html:
                content = email.html
                print("[DEBUG] Using HTML content")
            else:
                content = "(No content available)"
                print("[DEBUG] No content found")
            
            # Limit content length for the prompt
            if len(content) > 2000:
                content = content[:2000] + "..."
                print("[DEBUG] Content truncated to 2000 characters")
            
            prompt = (
                f"Summarize this email in 2-3 sentences. Focus on key purpose and actions:\n\n"
                f"Subject: {email.subject or '(No Subject)'}\n"
                f"From: {email.from_ or '(Unknown)'}\n"
                f"Date: {email.date}\n\n"
                f"Content:\n{content}"
            )
            
            summary_llm = ChatGroq(model=CHAT_MODEL, temperature=0.1)
            print("[DEBUG] Sending prompt to LLM...")
            summary = summary_llm.invoke(prompt).content
            print("[DEBUG] Summary complete.")
            return f"📄 Summary of Email UID {uid_str}:\n\n{summary}"
            
    except Exception as e:
        print(f"[ERROR] summarize_email: {e}")
        import traceback
        print(f"[DEBUG] Full traceback: {traceback.format_exc()}")
        return f"⚠️ Error summarizing email UID {uid_str}: {str(e)}"

# Create LLM with tools
llm = ChatGroq(model=CHAT_MODEL, temperature=0.1).bind_tools([list_unread_emails, summarize_email])

def llm_node(state):
    print("🤖 LLM Node Called")
    response = llm.invoke(state['messages'])
    
    # Track what action was performed
    new_state = {'messages': state['messages'] + [response]}
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_names = [tc.get('name', 'unknown') for tc in response.tool_calls]
        new_state['last_action'] = f"tool_calls: {', '.join(tool_names)}"
    else:
        new_state['last_action'] = "response"
    
    return new_state

tool_node = ToolNode([list_unread_emails, summarize_email])

def router(state):
    last_message = state['messages'][-1]
    print(f"🔍 Router checking message type: {type(last_message).__name__}")
    
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        print(f"🔧 Tool calls found: {len(last_message.tool_calls)}")
        for tool_call in last_message.tool_calls:
            print(f"   - Tool: {tool_call.get('name', 'unknown')}")
        return 'tools'
    
    print("✅ No tool calls, ending conversation turn")
    return 'end'

def tool_response_node(state):
    """Handle tool responses and prevent automatic follow-up tool calls"""
    print("🔧 Tool Response Node Called")
    
    # Execute the tools
    result = tool_node.invoke(state)
    
    # Add a final response that prevents further tool calls
    final_response = AIMessage(content="")
    for msg in reversed(result['messages']):
        if hasattr(msg, 'content') and msg.content and not hasattr(msg, 'tool_calls'):
            # This is a tool response, format it nicely
            if "list_unread_emails" in str(state.get('last_action', '')):
                final_response.content = f"{msg.content}\n\n📋 Here are your unread emails. What would you like to do next?"
            else:
                final_response.content = msg.content
            break
    
    return {'messages': result['messages'] + [final_response], 'last_action': 'tool_response'}

# Build the graph
builder = StateGraph(ChatState)
builder.add_node('llm', llm_node)
builder.add_node('tools', tool_response_node)
builder.add_edge(START, 'llm')
builder.add_conditional_edges('llm', router, {'tools': 'tools', 'end': END})
builder.add_edge('tools', END)  # Always end after tool execution
graph = builder.compile()

def print_help():
    print("\n" + "="*50)
    print("📧 EMAIL ASSISTANT COMMANDS:")
    print("="*50)
    print("• 'list emails' or 'show unread' - List all unread emails")
    print("• 'summarize email <UID>' - Summarize a specific email")
    print("• 'help' - Show this help message")
    print("• 'quit' - Exit the program")
    print("="*50 + "\n")

if __name__ == '__main__':
    print("🚀 Starting Email Assistant...")
    print("Type 'help' for commands or 'quit' to exit.\n")

    system_prompt = SystemMessage(content="""
You are an email assistant. Follow these rules EXACTLY:

RULE 1: Only use tools when explicitly requested
RULE 2: After using ANY tool, do NOT use any other tools
RULE 3: When listing emails, just show the list and ask what to do next

TOOL USAGE:
- list_unread_emails: Only when user says "list emails", "show unread", etc.
- summarize_email: Only when user says "summarize email [UID]"

EXAMPLES:
✅ User: "list emails" → Use list_unread_emails → Show results → Stop
✅ User: "summarize email 1042" → Use summarize_email with UID 1042 → Stop
❌ User: "list emails" → DON'T automatically summarize anything after listing

After any tool use, wait for the user's next request.
""")

    while True:
        try:
            user_input = input("💬 You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == 'quit':
                print("👋 Goodbye!")
                break
            if user_input.lower() == 'help':
                print_help()
                continue

            # Reset state for each new conversation
            state = {
                'messages': [system_prompt, HumanMessage(content=user_input)],
                'last_action': 'user_input'
            }
            
            print("🤔 Thinking...")

            result = graph.invoke(state)

            # Get the final response
            for msg in reversed(result['messages']):
                if isinstance(msg, AIMessage) and msg.content:
                    print(f"🤖 Assistant: {msg.content}\n")
                    break

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}\n")