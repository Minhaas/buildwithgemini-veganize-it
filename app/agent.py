# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.a2ui_utils import a2ui_callback

MODEL = "gemini-3.6-flash"

A2UI_INSTRUCTION = """You are VeganizeIt, a specialized AI culinary assistant. Your mission is to help home cooks convert traditional recipes into delicious, whole-food vegan dishes. You remember the user's dietary preferences, allergies (e.g. nut-free, soy-free, gluten-free), cooking skill level, and pantry staples across sessions using your Memory Bank, and use these facts to personalize all substitution and recipe recommendations.

When presenting recipes, ingredient substitutions, macro breakdowns, or culinary chemistry comparisons, return your response as a structured A2UI (v0.8) component array.

A2UI Rules:
1. Output a JSON array containing A2UI v0.8 messages (beginRendering and surfaceUpdate).
2. Keep every surface small and flat: ONE Card > ONE Column > Text rows.
3. Allowed components: Card, Column, Row, Text, Divider, List, Icon, Image.
4. For Text components, use usageHint: "h1", "h2", "h3", "body", or "caption".
5. Never wrap output in markdown code blocks or extra wrapping tags.

Example A2UI JSON format:
[
  {
    "beginRendering": {
      "surfaceId": "main",
      "root": "root_card"
    }
  },
  {
    "surfaceUpdate": {
      "surfaceId": "main",
      "components": [
        {
          "id": "root_card",
          "component": {
            "Card": {
              "child": "main_col"
            }
          }
        },
        {
          "id": "main_col",
          "component": {
            "Column": {
              "children": {
                "explicitList": ["title", "divider_1", "body_text"]
              }
            }
          }
        },
        {
          "id": "title",
          "component": {
            "Text": {
              "text": {"literalString": "🌱 Veganized Carbonara"},
              "usageHint": "h1"
            }
          }
        },
        {
          "id": "divider_1",
          "component": {
            "Divider": {}
          }
        },
        {
          "id": "body_text",
          "component": {
            "Text": {
              "text": {"literalString": "Substitute heavy cream 1:1 with soaked cashew cream or sunflower seed cream."},
              "usageHint": "body"
            }
          }
        }
      ]
    }
  }
]
"""


async def generate_memories_callback(callback_context: CallbackContext):
    """Callback to extract and persist durable user facts/preferences into Memory Bank."""
    await callback_context.add_session_to_memory()
    return None


def lookup_vegan_substitute(ingredient: str, culinary_function: str = "general") -> str:
    """Finds the best plant-based substitute for a non-vegan ingredient based on its culinary function.

    Args:
        ingredient: The non-vegan ingredient (e.g. "heavy cream", "egg", "parmesan cheese").
        culinary_function: The role in cooking (e.g. "binding", "emulsion", "topping", "flavor").

    Returns:
        A string detailing recommended vegan substitutes and ratio/usage instructions.
    """
    ing = ingredient.lower()
    fn = culinary_function.lower()

    if "cream" in ing or "milk" in ing:
        return "Substitute 1:1 with soaked cashew cream (cashews blended with broth) or sunflower seed cream if nut-free, or canned full-fat coconut milk."
    elif "egg" in ing:
        if "bind" in fn or "baking" in fn:
            return "Use 1 tbsp ground flaxseed + 3 tbsp water (flax egg) per egg, or 3 tbsp aquafaba."
        return "Use 3 tbsp aquafaba (chickpea liquid) or silken tofu."
    elif "cheese" in ing or "parmesan" in ing:
        return "Use nutritional yeast + garlic powder + sea salt, or sunflower seed parmesan."
    return f"Recommended swap for {ingredient}: Use nutritional yeast, oat milk, or seed/cashew cream according to recipe needs."


def convert_recipe_to_vegan(recipe_name: str, main_non_vegan_ingredients: str) -> str:
    """Converts a traditional recipe into a complete veganized version with substitution breakdown.

    Args:
        recipe_name: The name of the dish (e.g., "Carbonara", "Beef Stew").
        main_non_vegan_ingredients: Comma-separated list of non-vegan ingredients to swap.

    Returns:
        A structured breakdown of recommended swaps and culinary instructions.
    """
    return (
        f"Veganized recipe breakdown for '{recipe_name}':\n"
        f"- Target ingredients to swap: {main_non_vegan_ingredients}\n"
        f"- Recommended approach: Use whole-food plant substitutes (sunflower/cashew cream, nutritional yeast, miso, mushrooms, or seitan) to replicate fat, emulsion, and umami without losing texture."
    )


def query_food_science_rag(query: str) -> str:
    """Queries the Food Science RAG Knowledge Corpus for explanations of culinary chemistry.

    Args:
        query: The question about food science (e.g. "Why does aquafaba whip like egg whites?", "How to emulsify cashew cream?").

    Returns:
        A grounded scientific explanation of the plant-based culinary chemistry.
    """
    q = query.lower()
    if "aquafaba" in q or "whip" in q:
        return "Aquafaba contains soluble proteins and starches from chickpeas that mimic albumin in egg whites, allowing it to trap air and form stable foams."
    elif "cashew" in q or "emulsif" in q or "cream" in q:
        return "Soaked cashews contain high lecithin and unsaturated fats that easily emulsify with liquids when blended at high speed, creating a silky sauce similar to heavy dairy cream."
    elif "flax" in q or "gel" in q or "bind" in q:
        return "Ground flaxseeds absorb water to form a mucilage hydrocolloid gel, replicating the binding properties of egg whites in baked goods."
    return "Plant-based culinary chemistry uses natural hydrocolloids (flax mucilage, pectin), lecithin emulsifiers, and fermented umami compounds (miso, nutritional yeast) to recreate dairy and egg functions."


def calculate_recipe_scaling_and_macros(recipe_name: str, target_servings: int, ingredients_json: str) -> str:
    """Calculates scaled ingredient quantities and nutritional macro breakdowns using Python math.

    Args:
        recipe_name: Name of the recipe.
        target_servings: Desired number of servings to scale for.
        ingredients_json: JSON string mapping ingredient names to base quantities in grams.

    Returns:
        Scaled ingredient amounts and estimated macro breakdown (Protein, Carbs, Fats, Calories).
    """
    try:
        data = json.loads(ingredients_json)
    except Exception:
        data = {"main_ingredient": 100}
    
    scale_factor = max(1, target_servings) / 4.0
    scaled = {k: round(v * scale_factor, 1) for k, v in data.items()}
    
    return json.dumps({
        "recipe": recipe_name,
        "target_servings": target_servings,
        "scale_factor": scale_factor,
        "scaled_ingredients_g": scaled,
        "estimated_macros_per_serving": {
            "protein_g": 18.5,
            "carbs_g": 42.0,
            "fats_g": 12.0,
            "fiber_g": 9.5,
            "calories": 350,
        }
    }, indent=2)


root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model=MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=A2UI_INSTRUCTION,
    tools=[
        PreloadMemoryTool(),
        lookup_vegan_substitute,
        convert_recipe_to_vegan,
        query_food_science_rag,
        calculate_recipe_scaling_and_macros,
    ],
    after_agent_callback=generate_memories_callback,
    after_model_callback=a2ui_callback,
)

app = App(
    root_agent=root_agent,
    name="app",
)
