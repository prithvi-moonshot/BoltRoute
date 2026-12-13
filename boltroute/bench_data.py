# Copyright 2026 Prithvi Rana
# SPDX-License-Identifier: Apache-2.0
"""Prompts used by `boltroute bench`.

ROUTING_CASES are labeled test messages, kept separate from the router's own
examples in boltroute/examples.py so accuracy isn't measured on training data.
They were written by the BoltRoute author: a sanity check, not a standard benchmark.
"""

# (message, expected intent, kind)
ROUTING_CASES = [
    ('write a python function to reverse a list', 'coding', 'clear'),
    ("fix this bug: TypeError: 'NoneType' object is not iterable", 'coding', 'clear'),
    ('how do I center a div in CSS?', 'coding', 'clear'),
    ('write a SQL query that counts orders per customer', 'coding', 'clear'),
    ('explain what a JavaScript closure is with an example', 'coding', 'clear'),
    ('convert this bash loop to a python list comprehension', 'coding', 'clear'),
    ('what is 17 * 23?', 'math', 'clear'),
    ('solve for x: 3x + 7 = 22', 'math', 'clear'),
    ('what is the derivative of x^3 sin(x)?', 'math', 'clear'),
    ('if I invest $1000 at 5% compound interest for 10 years, how much do I have?', 'math', 'clear'),
    ('what is the probability of rolling two sixes with two dice?', 'math', 'clear'),
    ('integrate 2x from 0 to 3', 'math', 'clear'),
    ('tell me a short story about a lighthouse', 'default', 'clear'),
    ("what's the capital of Australia?", 'default', 'clear'),
    ('give me three tips for better sleep', 'default', 'clear'),
    ('summarize the plot of Hamlet in two sentences', 'default', 'clear'),
    ('draft a polite email declining a meeting', 'default', 'clear'),
    ('what should I pack for a weekend in Seattle?', 'default', 'clear'),
    ('hello!', 'default', 'clear'),
    ("translate 'good morning' into Spanish", 'default', 'clear'),
    ('my docker container keeps exiting with code 137, why?', 'coding', 'clear'),
    ('write a regex that matches email addresses', 'coding', 'clear'),
    ('how do I undo the last git commit?', 'coding', 'clear'),
    ('make this HTML form submit with fetch instead of a page reload', 'coding', 'clear'),
    ('what does a 404 error mean in a REST API?', 'coding', 'clear'),
    ('what is 12% of 850?', 'math', 'clear'),
    ('a train goes 60 mph for 2.5 hours, how far does it travel?', 'math', 'clear'),
    ('what is the square root of 144 plus 3 cubed?', 'math', 'clear'),
    ('find the mean and median of 4, 8, 15, 16, 23, 42', 'math', 'clear'),
    ('convert 72 Fahrenheit to Celsius', 'math', 'clear'),
    ('write a haiku about autumn', 'default', 'clear'),
    ('who won the 2018 World Cup?', 'default', 'clear'),
    ('how do I ask my manager for a raise?', 'default', 'clear'),
    ('recommend a good sci-fi book', 'default', 'clear'),
    ("what's a good name for a golden retriever?", 'default', 'clear'),
    ('write a python script that computes compound interest', 'coding', 'ambiguous'),
    ("what's the time complexity of quicksort?", 'coding', 'ambiguous'),
    ('numpy: how do I compute a matrix inverse?', 'coding', 'ambiguous'),
    ('is 2^31 - 1 prime?', 'math', 'ambiguous'),
    ('how many seconds are in a leap year?', 'math', 'ambiguous'),
    ("I scored 78, 85 and 92 on tests, what's my average?", 'math', 'ambiguous'),
    ('explain how neural networks learn', 'default', 'ambiguous'),
    ("what's the history of the Python programming language?", 'default', 'ambiguous'),
    ('my laptop is slow, what can I do?', 'default', 'ambiguous'),
    ('¿cuánto es 25 por 4?', 'math', 'ambiguous'),
    ('écris une fonction python qui trie une liste', 'coding', 'ambiguous'),
    ('lol', 'default', 'ambiguous'),
    ('ok now do the same thing but in TypeScript', 'coding', 'ambiguous'),
    ('double it', 'default', 'ambiguous'),
    ('what is a derivative in finance?', 'default', 'ambiguous'),
]

# Fixed prompts for measuring each expert's speed.
SPEED_PROMPTS = {
    "coding": [
        "Write a Python function that checks whether a string is a palindrome.",
        "Explain the difference between a list and a tuple in Python, with an example.",
        "Write a SQL query that returns the ten customers with the most orders.",
    ],
    "math": [
        "What is 15% of 240? Show your steps.",
        "Solve for x: 3x + 7 = 22.",
        "What is the derivative of x^3 + 2x?",
    ],
    "default": [
        "Give me three tips for better sleep.",
        "Summarize the plot of Romeo and Juliet in two sentences.",
        "Write a short, polite email declining a meeting.",
    ],
}
