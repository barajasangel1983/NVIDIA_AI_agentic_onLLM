from langchain_core.output_parsers import PydanticOutputParser


def get_schema_hint(schema_obj) -> str:
    """Render a Pydantic model's format instructions, escaped for use inside an f-string/.format() prompt template."""
    return (
        PydanticOutputParser(pydantic_object=schema_obj)
        .get_format_instructions()
        .replace("{", "{{")
        .replace("}", "}}")
    )


SCHEMA_HINT = (
    "The output should be formatted as a JSON instance that conforms to the JSON schema below."
    '\n\nAs an example, for the schema {"properties": {"foo": {"title": "Foo", "description":'
    ' "a list of strings", "type": "array", "items": {"type": "string"}}}, "required": ["foo"]}'
    '\nthe object {"foo": ["bar", "baz"]} is a well-formatted instance of the schema.'
    ' The object {"properties": {"foo": ["bar", "baz"]}} is not well-formatted.'
    "\n\nHere is the output schema:\n"
).replace("{", "{{").replace("}", "}}") + "```\n{schema_hint}\n```"
