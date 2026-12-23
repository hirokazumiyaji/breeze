//! The tool call format of Muse Glimmer 1.5.

use crate::json::{OrderedJson, render_string};
use crate::muse_tokenizer::escape_content;
use crate::tokenizer::{ToolCall, render_as_text};

const CALL_FORMAT: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
"#;

const CALL_EXAMPLES: &str = r#"
Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

/// A function that the model may call.
#[derive(Debug)]
pub struct Function {
    name: String,
    description: String,
    parameters: OrderedJson,
}

impl Function {
    /// Complete the schema of the parameters like the official chat template.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        mut parameters: Vec<(String, OrderedJson)>,
    ) -> Self {
        if parameters.is_empty() {
            parameters = vec![
                (
                    String::from("type"),
                    OrderedJson::String(String::from("object")),
                ),
                (String::from("properties"), OrderedJson::Object(Vec::new())),
            ];
        }
        if parameters
            .iter()
            .all(|(key, _)| key != "additionalProperties")
        {
            parameters.push((
                String::from("additionalProperties"),
                OrderedJson::Bool(false),
            ));
        }
        Self {
            name: name.into(),
            description: description.into(),
            parameters: OrderedJson::Object(parameters),
        }
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }
}

pub(crate) fn render_functions(functions: &[Function]) -> String {
    let mut lines = String::new();
    for function in functions {
        lines.push_str("{\"name\": ");
        render_string(&function.name, &mut lines);
        lines.push_str(", \"description\": ");
        render_string(&function.description, &mut lines);
        lines.push_str(", \"parameters\": ");
        function.parameters.render_json(&mut lines);
        lines.push_str("}\n");
    }
    format!("{CALL_FORMAT}{}{CALL_EXAMPLES}", escape_content(&lines))
}

pub(crate) fn escape_header(text: &str) -> String {
    escape_content(text).replace(['\r', '\n'], " ")
}

fn escape_attribute(text: &str) -> String {
    escape_header(text)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub(crate) fn render_call(call: &ToolCall) -> String {
    let mut parameters = String::new();
    for (key, value) in call.arguments() {
        let mut text = String::new();
        render_as_text(value, &mut text);
        parameters.push_str(&format!(
            "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
            escape_attribute(key),
            escape_content(&text)
        ));
    }
    format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n{parameters}</atem:invoke>\n</atem:function_calls>",
        escape_attribute(call.name())
    )
}

pub(crate) fn render_result(name: &str, result: &str) -> String {
    format!(
        "<tool_output name=\"{}\">\n{result}\n</tool_output>",
        escape_attribute(name)
    )
}
