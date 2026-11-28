import os
import pandas as pd


def _build_prompt(provider, task, target, importance, metrics, model_name):
    top = importance.head(15)
    rows = "\n".join(
        f"- {row['Feature']}: mean importance={row['Importance (mean)']:.6f}, "
        f"standard deviation={row['Importance (std)']:.6f}"
        for _, row in top.iterrows()
    )
    metric_text = ", ".join(f"{key}: {value}" for key, value in metrics.items())
    return f"""
You are a practical machine-learning mentor. Explain these feature-importance results in clear,
beginner-friendly language. Do not claim causation and do not invent facts about the dataset.

Prediction task: {task}
Target column: {target}
Model: {model_name}
Held-out test metrics: {metric_text}

Permutation importance (top features):
{rows}

Please include:
1. A short overall interpretation.
2. The three most important features and what their ranking means.
3. Features with near-zero or negative importance, if any.
4. Practical advice on which features to investigate or retain during model building.
5. Important cautions: permutation importance is model- and test-set-dependent; correlated
   features may share importance; importance is not causation.

Do not describe importance values as percentages. Do not assume that a low-ranked feature
should automatically be deleted. Use headings and concise bullet points.
"""


def explain_importance(provider, task, target, importance: pd.DataFrame, metrics, model_name):
    prompt = _build_prompt(provider, task, target, importance, metrics, model_name)

    if provider == "Groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing. Add it to your .env file or Streamlit secrets.")
        from groq import Groq
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[
                {"role": "system", "content": "You explain machine-learning results accurately."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1200,
        )
        return response.choices[0].message.content

    if provider == "Gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file or Streamlit secrets.")
        from google import genai
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )
        return response.text or "The model returned an empty response."

    raise ValueError("Choose Groq or Gemini.")
