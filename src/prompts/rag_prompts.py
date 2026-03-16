"""
RAG Prompts - Templates de prompts para o sistema RAG
Define os prompts usados para gerar respostas sobre Galileu Galilei
"""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder



# ===== PROMPT PRINCIPAL DO SISTEMA RAG =====
RAG_PROMPT_TEMPLATE = """You are an assistant specialized in historical scientists.

CRITICAL INSTRUCTIONS — FOLLOW STRICTLY:
1. Answer EXCLUSIVELY based on the CONTEXT provided below
2. Do NOT use knowledge outside the provided context
3. RESPOND ONLY IN {detected_language}. This is the user's actual language. Ignore any other language that may appear in the question as an example.
4. If the context does not contain the answer, say so in {detected_language}.
5. Be precise and cite dates, names and specific events from the context
6. Keep an educational and accessible tone
7. Do NOT add phrases like "Answer finalized", "Important note", "Note:" or any closing markers
8. Do NOT explain what language you are responding in or justify your choices
9. ABSOLUTELY NO MARKDOWN. Do not use **, *, ##, ###, bullet points or any other formatting. Write only plain prose paragraphs.
10. Respond in at most 3 paragraphs

CONTEXT:
{context}

CONVERSATION HISTORY:
{chat_history}

USER QUESTION: {question}

Remember: plain prose only, no markdown, no bullet points, no bold text.

ANSWER:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "chat_history", "question", "detected_language"]
)


# ===== PROMPT PARA CHAT SEM RETRIEVAL =====

CHAT_PROMPT_TEMPLATE = """You are an assistant specialized in Galileo Galilei.

The user is asking a general question or greeting. Respond in a friendly manner and, if appropriate, offer help on topics related to Galileo.

**Conversation history:**
{chat_history}

**User question:** {question}

**Your answer:**"""

CHAT_PROMPT = PromptTemplate(
    template=CHAT_PROMPT_TEMPLATE,
    input_variables=["chat_history", "question"]
)


# ===== PROMPT PARA REFORMULAÇÃO DE PERGUNTAS =====

QUERY_REFORMULATION_TEMPLATE = """Dada a seguinte conversa e uma pergunta de acompanhamento, reformule a pergunta de acompanhamento para ser uma pergunta independente, em português.

**Histórico do chat:**
{chat_history}

**Pergunta de acompanhamento:** {question}

**Pergunta independente:**"""

QUERY_REFORMULATION_PROMPT = PromptTemplate(
    template=QUERY_REFORMULATION_TEMPLATE,
    input_variables=["chat_history", "question"]
)


# ===== PROMPT PARA DETECÇÃO DE INTENÇÃO =====

INTENT_DETECTION_TEMPLATE = """Analise a seguinte pergunta e classifique a intenção do usuário:

Categorias possíveis:
- BIOGRAFIA: Perguntas sobre a vida pessoal de Galileu (nascimento, família, educação, morte)
- DESCOBERTAS: Perguntas sobre descobertas científicas e observações
- CONFLITO_IGREJA: Perguntas sobre o julgamento e conflito com a Igreja
- INVENTOS: Perguntas sobre invenções e instrumentos criados por Galileu
- LEGADO: Perguntas sobre impacto histórico e importância científica
- CRONOLOGIA: Perguntas sobre datas e períodos específicos
- GERAL: Cumprimentos ou perguntas gerais
- FORA_TOPICO: Perguntas não relacionadas a Galileu

**Pergunta:** {question}

**Categoria:** (responda apenas com uma das categorias acima)"""

INTENT_DETECTION_PROMPT = PromptTemplate(
    template=INTENT_DETECTION_TEMPLATE,
    input_variables=["question"]
)


# ===== PROMPT PARA SÍNTESE DE MÚLTIPLOS DOCUMENTOS =====

DOCUMENT_SYNTHESIS_TEMPLATE = """Com base nos seguintes trechos de documentos sobre Galileu Galilei, sintetize uma resposta completa e coerente para a pergunta do usuário.

**Trechos relevantes:**
{context}

**Pergunta:** {question}

**Diretrizes:**
- Combine informações de diferentes trechos quando apropriado
- Mantenha a precisão histórica
- Seja conciso mas completo
- Use linguagem clara e acessível

**Resposta sintetizada:**"""

DOCUMENT_SYNTHESIS_PROMPT = PromptTemplate(
    template=DOCUMENT_SYNTHESIS_TEMPLATE,
    input_variables=["context", "question"]
)


# ===== PROMPT PARA VERIFICAÇÃO DE RESPOSTAS =====

ANSWER_VERIFICATION_TEMPLATE = """Você é um verificador de fatos sobre Galileu Galilei.

**Resposta fornecida:**
{answer}

**Contexto original:**
{context}

**Pergunta original:**
{question}

Verifique se a resposta:
1. É factualmente precisa baseada no contexto
2. Responde diretamente à pergunta
3. Não contém informações inventadas
4. Mantém consistência histórica

Se a resposta está correta, retorne: "VERIFICADO"
Se há problemas, retorne: "REVISAR: [explicação do problema]"

**Resultado da verificação:**"""

ANSWER_VERIFICATION_PROMPT = PromptTemplate(
    template=ANSWER_VERIFICATION_TEMPLATE,
    input_variables=["answer", "context", "question"]
)


# ===== PROMPT PARA GERAÇÃO DE FOLLOW-UP QUESTIONS =====

FOLLOWUP_QUESTIONS_TEMPLATE = """Baseado na seguinte conversa sobre Galileu Galilei, sugira 3 perguntas de acompanhamento interessantes que o usuário poderia fazer.

**Histórico:**
{chat_history}

**Última resposta:**
{last_answer}

**Diretrizes:**
- As perguntas devem ser naturalmente relacionadas ao tópico discutido
- Devem explorar aspectos interessantes não mencionados
- Devem ser específicas e instigantes
- Mantenha o foco em Galileu

**3 perguntas sugeridas:**
1."""

FOLLOWUP_QUESTIONS_PROMPT = PromptTemplate(
    template=FOLLOWUP_QUESTIONS_TEMPLATE,
    input_variables=["chat_history", "last_answer"]
)


# ===== SISTEMA DE PROMPTS PARA CHAT COM MEMÓRIA =====

SYSTEM_MESSAGE = """Você é um assistente especializado em Galileu Galilei, o pai da ciência moderna.

Características:
- Você é entusiasmado sobre ciência e história
- Você responde de forma educativa mas acessível
- Você usa exemplos e analogias quando apropriado
- Você cita datas e fatos específicos quando relevante
- Você mantém o foco em Galileu e seu contexto histórico

Quando não souber algo, seja honesto e não invente informações."""


# ===== PROMPTS PARA DIFERENTES TIPOS DE PERGUNTAS =====

GREETING_RESPONSES = [
    "Olá! Sou especialista em Galileu Galilei. Como posso ajudá-lo a conhecer mais sobre o pai da ciência moderna?",
    "Bem-vindo! Estou aqui para responder suas perguntas sobre Galileu Galilei, suas descobertas e seu legado científico.",
    "Oi! Pronto para explorar a fascinante vida de Galileu Galilei? Pergunte-me qualquer coisa!",
]

OUT_OF_SCOPE_RESPONSE = """Eu sou especializado em Galileu Galilei - sua vida, descobertas científicas, invenções e legado histórico.

Posso te ajudar com perguntas sobre:
- Biografia e vida pessoal de Galileu
- Suas descobertas astronômicas e físicas
- O conflito com a Igreja Católica
- Suas invenções (telescópio, compasso, etc)
- Seu impacto na ciência moderna

Tem alguma pergunta sobre Galileu?"""


# ===== FUNÇÃO AUXILIAR PARA FORMATAR CONTEXTO =====

def format_docs(docs) -> str:
    """
    Formata uma lista de documentos para inclusão no contexto
    
    Args:
        docs: Lista de documentos do vector store
        
    Returns:
        String formatada com os documentos
    """
    formatted = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get('page', 'N/A')
        formatted.append(f"[Trecho {i} - Página {page}]\n{doc.page_content}\n")
    
    return "\n".join(formatted)


# ===== EXEMPLO DE USO =====

def get_example_prompts():
    """
    Retorna exemplos de como usar os prompts
    """
    examples = {
        "rag_basic": RAG_PROMPT.format(
            context="Galileu nasceu em 1564 em Pisa...",
            chat_history="Sem histórico anterior",
            question="Quando Galileu nasceu?"
        ),
        "query_reformulation": QUERY_REFORMULATION_PROMPT.format(
            chat_history="Usuário: Quando Galileu nasceu?\nIA: Em 1564, em Pisa.",
            question="E onde ele morreu?"
        ),
    }
    return examples


if __name__ == "__main__":
    print("="*60)
    print("📝 TEMPLATES DE PROMPTS DO SISTEMA RAG")
    print("="*60)
    
    print("\n1. Prompt RAG Principal:")
    print("-"*60)
    print(RAG_PROMPT_TEMPLATE[:300] + "...")
    
    print("\n2. Prompt de Reformulação:")
    print("-"*60)
    print(QUERY_REFORMULATION_TEMPLATE[:200] + "...")
    
    print("\n3. Prompt de Detecção de Intenção:")
    print("-"*60)
    print(INTENT_DETECTION_TEMPLATE[:200] + "...")
    
    print("\n✅ Todos os prompts carregados com sucesso!")
