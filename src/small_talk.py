"""Friendly replies to greetings, thanks, "okay", "bye" and "what can you do?".

Without this, "hi" goes through the whole RAG pipeline: the retriever finds
nothing useful, and the bot answers "I don't have enough information in the
document", which feels strange. It also uses a Gemini request for nothing.

Only SHORT messages count as small talk, so a real question that starts with
a greeting ("hi, how long is the warranty?") still goes to the document.
"""

import re

MAX_WORDS = 6

GREETING = r"(hi|hii+|hello|hey|hey there|hiya|good (morning|afternoon|evening)|namaste)"
THANKS = r"(thanks?|thank you( so much| very much)?|thx|ty|much appreciated)"
OK = r"(ok|okay|okey|k|cool|great|nice|got it|alright|all right|fine|sure|perfect|awesome|understood)"
BYE = r"(bye|goodbye|good bye|see you|see ya|that'?s all|that is all|done|exit|quit)"
HOW_ARE_YOU = r"(how are you|how r u|how'?s it going)"
ABOUT = r"(who are you|what are you|what can you do|help|how does this work|how do i use (this|you))"

REPLIES = [
    (GREETING, "Hello! Ask me anything about your document, and I'll answer with the pages my answer comes from."),
    (HOW_ARE_YOU, "I'm ready to help! What would you like to know about your document?"),
    (THANKS, "You're welcome! Feel free to ask another question about the document."),
    (OK, "Great! Ask another question whenever you're ready."),
    (BYE, "Goodbye! Come back any time you have questions about a document."),
    (ABOUT, "I'm DocuQA. I answer questions using only the document you uploaded, and I show the "
            "sources and page numbers for each answer. If the answer isn't in the document, I'll say so."),
]
_PATTERNS = [(re.compile(rf"^{p}( (there|again|docuqa|bot))?$"), reply) for p, reply in REPLIES]


def _clean(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z' ]+", " ", text)          # drop punctuation, emojis and digits
    return " ".join(text.split())


def small_talk_reply(message: str):
    """Returns a friendly reply if the message is small talk, otherwise None."""
    clean = _clean(message)
    if not clean or len(clean.split()) > MAX_WORDS:
        return None
    for pattern, reply in _PATTERNS:
        if pattern.match(clean):
            return reply
    return None