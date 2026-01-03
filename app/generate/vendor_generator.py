from typing import List, Dict, Any

try:
    import openai
except ImportError:
    openai = None

from app.config import OPENAI_API_KEY


class VendorExplanationGenerator:
    """
    Generates natural language explanations for recommended vendors
    """

    def __init__(self):
        self.ai_enabled = False

        if OPENAI_API_KEY and openai is not None:
            openai.api_key = OPENAI_API_KEY
            self.ai_enabled = True

    # -------------------------------------------------
    # Public API
    # -------------------------------------------------
    def generate_explanations(
        self,
        query: str,
        vendors: List[Dict[str, Any]],
        event_context: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Generate explanations for each vendor
        """

        results = []

        for vendor in vendors:
            if self.ai_enabled:
                explanation = self._generate_ai_explanation(
                    query, vendor, event_context
                )
            else:
                explanation = self._fallback_explanation(vendor)

            results.append({
                "serviceId": vendor.get("vendor_id"),
                "explanation": explanation
            })

        return results

    # -------------------------------------------------
    # AI-Based Explanation
    # -------------------------------------------------
    def _generate_ai_explanation(
        self,
        query: str,
        vendor: Dict[str, Any],
        context: Dict[str, Any]
    ) -> str:
        """
        Generate explanation using LLM
        """

        prompt = self._build_prompt(query, vendor, context)

        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an AI assistant for an event management app. "
                            "Explain recommendations clearly and honestly. "
                            "Do NOT invent details."
                        )
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,
                max_tokens=120
            )

            return response.choices[0].message["content"].strip()

        except Exception:
            return self._fallback_explanation(vendor)

    # -------------------------------------------------
    # Prompt Builder
    # -------------------------------------------------
    def _build_prompt(
        self,
        query: str,
        vendor: Dict[str, Any],
        context: Dict[str, Any]
    ) -> str:
        """
        Build a controlled prompt to avoid hallucinations
        """

        return f"""
User query:
"{query}"

Event context:
- Event type: {context.get("event_type", "Not specified")}
- Budget: {context.get("budget", "Not specified")}
- Location: {context.get("location", "Not specified")}

Vendor details:
- Name: {vendor.get("vendor_name")}
- Category: {vendor.get("category")}
- Location: {vendor.get("location")}
- Price: ₹{vendor.get("price")}
- Rating: {vendor.get("rating")} stars
- Reviews: {vendor.get("review_count")}
- Experience: {vendor.get("experience")}

Explain in 2–3 concise sentences why this vendor is suitable.
Do not mention missing data.
""".strip()

    # -------------------------------------------------
    # Safe Fallback Explanation
    # -------------------------------------------------
    def _fallback_explanation(self, vendor: Dict[str, Any]) -> str:
        """
        Used when AI is unavailable
        """

        return (
            f"{vendor.get('vendor_name')} is recommended due to its strong "
            f"rating of {vendor.get('rating')} stars, competitive pricing, "
            f"and experience in handling similar events."
        )


# -------------------------------------------------
# Manual Test
# -------------------------------------------------
if __name__ == "__main__":
    generator = VendorExplanationGenerator()

    sample_vendor = {
        "vendor_id": "vendor_photo_1",
        "vendor_name": "Capture Moments Studio",
        "category": "PHOTOGRAPHY",
        "location": "Mumbai, Maharashtra",
        "price": 25000,
        "rating": 4.9,
        "review_count": 89,
        "experience": "12+ years"
    }

    explanation = generator.generate_explanations(
        query="Best photographer for wedding",
        vendors=[sample_vendor],
        event_context={
            "event_type": "Wedding",
            "budget": 100000,
            "location": "Mumbai"
        }
    )

    print(explanation)
