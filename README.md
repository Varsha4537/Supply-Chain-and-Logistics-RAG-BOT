# Business Consultant RAG Bot (Groq Edition)

## Prerequisites

1.  **Install Python**: Ensure you have Python 3.10 or higher installed.
2.  **Groq API Key**: 
    - Go to [console.groq.com/keys](https://console.groq.com/keys)
    - Login (it's free) and create a New API Key.
    - Copy the key (starts with `gsk_`).

## Installation

1.  Open this folder in your terminal.
2.  Install the Python dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  **Setup Keys**:
    - Open the file `.env` in this folder.
    - Paste your key: `GROQ_API_KEY=gsk_your_key_here...`

## Running the App

1.  Start the application:
    ```bash
    streamlit run app.py
    ```
2.  The app will open in your browser.
3.  **Configuration**:
    - In the sidebar, enter the absolute path to your documents folder.
    - Click "Load Documents" to process them.
    - Start parsing!

## Usage

- Upload your business docs (PDF, TXT, DOCX) to your specified folder.
- Ask questions like "Analyze the risks in the attached contract" or "What is our revenue growth strategy?".

source venv/bin/activate