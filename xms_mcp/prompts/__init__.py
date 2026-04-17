import os

from jinja2 import Environment, FileSystemLoader, select_autoescape

# Initialize Jinja2 environment
jinja_env = Environment(
    loader=FileSystemLoader(os.path.dirname(__file__)),
    autoescape=select_autoescape(),
    trim_blocks=True,
    lstrip_blocks=True,
)
