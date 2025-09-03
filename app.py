import streamlit as st
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import Tool
import os
import ssl
import urllib3
import requests
from datetime import datetime, timedelta
from typing import Any, List, Dict
import json
import pandas as pd
import io



urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.environ['PYTHONHTTPSVERIFY'] = '0'
ssl._create_default_https_context = ssl._create_unverified_context

original_request = requests.Session.request
def custom_request(self, method, url, **kwargs):
    kwargs['verify'] = False
    return original_request(self, method, url, **kwargs)
requests.Session.request = custom_request

SEARCH_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a research specialist. For: {input}
    1. Search for 5-6 relevant articles
    2. Return EXACTLY 5-6 results with:
       - Title
       - URL
       - Content (minimum 300 characters)
       - Publication date
    3. Ensure diverse sources"""),
    MessagesPlaceholder("agent_scratchpad"),
    ("human", "{input}")
])

AGGREGATOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Combine these articles:
    {articles}
    - Remove duplicates
    - Organize by key themes
    - Maintain accuracy
    - Include dates
    - Keep important technical details"""),
    MessagesPlaceholder("agent_scratchpad"),
    ("human", "Create research document")
])

SUMMARIZER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Summarize:
    {content}
    - 3-5 key points
    - Include stats
    - Academic tone
    - Note source dates
    - Keep technical accuracy"""),
    MessagesPlaceholder("agent_scratchpad"),
    ("human", "Generate summary")
])

class NewsAPISearch:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://newsapi.org/v2"
        
    def search_news(self, query: str) -> List[Dict]:
        try:
            headers = {"X-Api-Key": self.api_key}
            params = {
                "q": query,
                "pageSize": 6,
                "language": "en",
                "sortBy": "relevancy",
                "from": (datetime.now() - timedelta(days=180)).strftime('%Y-%m-%d')
            }
            
            response = requests.get(
                f"{self.base_url}/everything",
                headers=headers,
                params=params,
                verify=False
            )
            
            if response.status_code == 200:
                articles = []
                for article in response.json().get('articles', [])[:6]:
                    content = article.get('content', '') or article.get('description', 'No content available')
                    articles.append({
                        'title': article.get('title', 'No title'),
                        'url': article.get('url', '#'),
                        'publishedAt': article.get('publishedAt', 'Date not available'),
                        'content': content[:500] + ('...' if len(content) > 500 else '')
                    })
                return articles
            return [{"error": f"API Error: {response.status_code}"}]
        except Exception as e:
            return [{"error": f"Search failed: {str(e)}"}]

# Streamlit UI
st.title("ARTICLE GENERATOR")
topic = st.text_input("Enter research topic:", placeholder="e.g., 'AI advancements 2024'")

if st.button("Generate Article") and topic:
    st.success(f"✅ Researching: {topic}")
    
    try:
        # Initialize components
        llm = ChatGroq(
            temperature=0.7,
            model_name="llama-3.3-70b-versatile",
            api_key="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"
        )
        
        news_searcher = NewsAPISearch(api_key="20b10ee4-bb30-4522-8a73-40b43f1fcea4")  
        
        def news_search_wrapper(query: str) -> str:
            results = news_searcher.search_news(query)
            return json.dumps(results)
        
        news_tool = Tool(
            name="NewsSearch",
            func=news_search_wrapper,
            description="Search for current news articles"
        )

        # Search for articles
        with st.spinner("🔍 Searching for articles..."):
            search_agent = create_tool_calling_agent(llm, [news_tool], SEARCH_PROMPT)
            search_executor = AgentExecutor(
                agent=search_agent,
                tools=[news_tool],
                handle_parsing_errors=True
            )
            search_results = search_executor.invoke({"input": topic})
            
            if 'output' not in search_results:
                st.error("No search results found")
                st.stop()
                
            try:
                articles = json.loads(search_results['output'])
            except:
                articles = [search_results['output']]
            
            st.subheader("📄 Found Articles")
            for i, article in enumerate(articles[:6], 1):
                if isinstance(article, dict):
                    with st.expander(f"Source {i}: {article.get('title', 'No title')}"):
                        st.markdown(f"""
                        **URL:** [{article.get('url', 'No URL')}]({article.get('url', '#')})  
                        **Published:** {article.get('publishedAt', 'Date not available')}
                        **Content:** {article.get('content', 'No content available')}
                        """)

        # Aggregate articles
        with st.spinner("📊 Combining information..."):
            aggregator_agent = create_tool_calling_agent(llm, [], AGGREGATOR_PROMPT)
            aggregator_executor = AgentExecutor(
                agent=aggregator_agent,
                tools=[],
                handle_parsing_errors=True
            )
            aggregated = aggregator_executor.invoke({
                "input": "Aggregate articles",
                "articles": json.dumps(articles),
                "agent_scratchpad": []
            })
            st.session_state.aggregated = aggregated['output']

        # Generate summary
        with st.spinner("✍️ Generating summary..."):
            summarizer_agent = create_tool_calling_agent(llm, [], SUMMARIZER_PROMPT)
            summarizer_executor = AgentExecutor(
                agent=summarizer_agent,
                tools=[],
                handle_parsing_errors=True
            )
            summary = summarizer_executor.invoke({
                "input": "Summarize content",
                "content": st.session_state.aggregated,
                "agent_scratchpad": []
            })
            st.session_state.summary = summary['output']

        # Display final results
        st.divider()
        st.subheader("📚 Research Summary")
        st.write(st.session_state.summary)
        
        st.subheader("🔍 Detailed Analysis")
        st.write(st.session_state.aggregated[:2000] + ("..." if len(st.session_state.aggregated) > 2000 else ""))
        
        # Create CSV download button
        st.divider()
        st.subheader("💾 Download Results")
        
        # Prepare data for CSV
        data = {
            "Summary": [st.session_state.summary],
            "Detailed Analysis": [st.session_state.aggregated]
        }
        df = pd.DataFrame(data)
        
        # Create download button
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download as CSV",
            data=csv,
            file_name=f"research_{topic[:20]}.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.stop()