# custom-gemini-client
Wrapper for elaborate Gemini API usage that was not yet supported by the genai library

```py
from custom_gemini_client import Gemini, FunctionTool
```
This imports:
- Gemini (class): a custom gemini client wrapper class
- FunctionTool (pydantic base model): used for function calling uniformed definition
  
## Basic Prompting Example

```py
gem = Gemini(
    api_key="YOUR_GEMINI_API_KEY",
    model="gemini-2.0-flash")

result = gem.generate("Explain overfitting in one paragraph.")
print(result)
```
**Output**
> Overfitting happens when a machine learning model learns the training data too well, capturing noise and random fluctuations instead of the underlying patterns. This results in excellent performance on the training data but poor generalization to new, unseen data. Essentially, the model becomes overly complex and tailored to the specific idiosyncrasies of the training set, making it unable to accurately predict outcomes for data it hasn't encountered before.

## Prompting With Context (System Prompt Equivalent)

```py
gem = Gemini(
    api_key="YOUR_GEMINI_API_KEY",
    model="gemini-2.0-flash",
    system_prompt="You are an expert machine learning teacher.",
    context=[
        "User prefers explanations with analogies.",
        "Responses must be concise."
    ]
)

result = gem.generate("What is gradient descent?")
print(result)
```

**Output**
> Imagine you're lost in a hilly landscape and want to reach the lowest valley. You can't see the entire landscape, just the ground immediately around you.
> 
> Gradient descent is like **feeling the slope of the ground with your feet and taking a small step downhill**. You repeat this process – feeling the slope and taking a step – until you reach a point where the ground is relatively flat, indicating you've reached a valley (hopefully the lowest one!).
> 
> In machine learning, the "landscape" is the error of your model, and the "valley" is the point of lowest error.  Gradient descent helps you find the best model parameters (your position in the landscape) by iteratively adjusting them to reduce the error.

## Structured Output (JSON Schema)

```py
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "hobbies": {
            "type": "array",
            "items": {"type": "string"}
        }
    },
    "required": ["name", "age"]
}

gem = Gemini(api_key="YOUR_GEMINI_API_KEY")

result = gem.structured_json(
    "Generate a fake person profile.", 
    schema
)
print(result)

```

**Output**

```
{
    'name': 'Akari Sato', 
    'age': 32, 
    'hobbies': [
        'reading', 
        'hiking', 
        'photography'
    ]
}
```


## Structured Output (Pydantic)

```py
from pydantic import BaseModel
from typing import List

class Person(BaseModel):
    name: str
    age: int
    hobbies: List[str]

gem = Gemini(api_key="YOUR_GEMINI_API_KEY")

result = gem.structured(
    prompt="Generate a random character.",
    model=Person
)

print(result)
print(result.name, result.age)

```

**Output**
```
name='Elara Meadowlight' 
age=27 
hobbies=['reading', 'hiking', 'painting', 'gardening']
```
> Elara Meadowlight 27

## Function Calling (Tools API)

Gemini function calling requires:
1. **Tool declaration** (API sends schema to Gemini)
2. User prompt
3. **Gemini responds** with a function_call request
4. **You execute** the function in Python
5. (optionally) send the function’s result back to Gemini to generate a high level response

### Define a function (tool) to be called by Gemini

```py
def greet_user(name: str):
    return f"Hello {name}, nice to meet you!"

def add_numbers(a: int, b: int):
    return a + b

from typing import Dict, Callable

tool_runtime: Dict[str, Callable] = {
    "greet_user": greet_user,
    "add_numbers": add_numbers
}
```

### Declare the tool with Pydantic

```py
greet_tool = FunctionTool(
    name="greet_user",
    description="Generate a friendly greeting.",
    parameters={
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"]
    }
)

math_tool = FunctionTool(
    name="add_numbers",
    description="Adds two integers.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "b": {"type": "integer"}
        },
        "required": ["a", "b"]
    }
)
```

### Register the tools to Gemini 

```py
gem = Gemini(
    api_key="YOUR_GEMINI_API_KEY",
    tools=[greet_tool, math_tool]
)
```

### Usage Example
```py
response = gem.generate_with_tools(
    "Please greet Alice cheerfully."
)

tool_call = gem.extract_tool_call(response)
print(tool_call)

func = tool_runtime[tool_call["name"]]
result = func(**tool_call["args"])
print(result)
```

**Output**
```
{
    'name': 'greet_user', 
    'args': {'name': 'Alice'}
}
```

> Hello Alice, nice to meet you!

## Multimodal Prompting

```py
gem = Gemini(
    api_key="YOUR_GEMINI_API_KEY",
)

result = gem.multimodal(
    prompt="Describe what's in this image.",
    image_paths=["cat.jpeg"]
)

print(result)
```

**Output**
> The image shows a fluffy orange cat nestled inside an open orange-yellow backpack. The backpack is sitting on a shelf, surrounded by other items.
>
> The shelf is part of a black bookcase. On the shelves above the cat and backpack are several books, a cardboard box, a package of wet wipes, and a plastic drawer organizer. To the left of the cat, there is a tall blue bottle, more books, and a box featuring what appears to be a model kit.
>
> The floor is a light-colored tile.


## Chat Sessions

```py
gem = Gemini(
    api_key="YOUR_GEMINI_API_KEY",
    system_prompt="You are a friendly helpful assistant."
)
user_message="Hello!"
print("**User**:", user_message)
print("**Gemini**:", gem.send(user_message=user_message))
user_message="Remember I like cats."
print("**User**:", user_message)
print("**Gemini**:", gem.send(user_message=user_message))
user_message="What animal do I like?"
print("**User**:", user_message)
print("**Gemini**:", gem.send(user_message=user_message))
```

**Output**
> **User**: Hello! 
> 
> **Gemini**: Hello! How can I help you today? 😊
> 
> **User**: Remember I like cats. 
> 
> **Gemini**: Okay, I will remember that you like cats! Hello! How can I help you today? 😊 Maybe tell me something interesting you've seen about cats recently? I'm always up for a good cat story! 
> 
> **User**: What animal do I like? 
> 
> **Gemini**: You like cats! 😊
