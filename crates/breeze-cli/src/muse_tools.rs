//! The tool call format of Muse Glimmer 1.5.

use crate::json::{OrderedJson, render_string};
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
#[derive(Debug, PartialEq, Eq)]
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

    pub(crate) fn render(&self) -> String {
        let mut output = String::from("{\"name\": ");
        render_string(&self.name, &mut output);
        output.push_str(", \"description\": ");
        render_string(&self.description, &mut output);
        output.push_str(", \"parameters\": ");
        self.parameters.render_json(&mut output);
        output.push('}');
        output
    }
}

pub(crate) fn render_functions(functions: &[Function]) -> String {
    let lines: String = functions
        .iter()
        .map(|function| function.render() + "\n")
        .collect();
    format!("{CALL_FORMAT}{lines}{CALL_EXAMPLES}")
}

pub(crate) fn escape_header(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
}

fn escape_attribute(text: &str) -> String {
    escape_header(text)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// How the text of a call begins.
pub(crate) fn render_call_start(name: &str) -> String {
    let name = escape_attribute(name);
    format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n")
}

/// The id of a call ends with the number of arguments that the model wrote. Clients may add
/// defaults, but only the same text matches the reply in the cache.
pub(crate) fn render_call(call: &ToolCall, functions: &[Function]) -> String {
    let written = call.id().and_then(|id| id.rsplit('_').next()?.parse().ok());
    let schemas = properties(functions, call.name());
    let is_default = |(key, value): &(String, OrderedJson)| {
        schemas.and_then(|schemas| schemas.get(key)?.get("default")) == Some(value)
    };
    let defaults = call.arguments().iter().filter(|pair| is_default(pair));
    let added = written == Some(call.arguments().len() - defaults.count());
    let mut parameters = String::new();
    for pair in call.arguments() {
        if added && is_default(pair) {
            continue;
        }
        let (key, value) = pair;
        let mut text = String::new();
        render_as_text(value, &mut text);
        parameters.push_str(&format!(
            "<atem:parameter name=\"{}\">{}</atem:parameter>\n",
            escape_attribute(key),
            text
        ));
    }
    let start = render_call_start(call.name());
    format!("{start}{parameters}</atem:invoke>\n</atem:function_calls>")
}

/// What stands before the result of a function.
pub(crate) fn render_result_start(name: &str) -> String {
    format!("<tool_output name=\"{}\">\n", escape_attribute(name))
}

/// What stands behind the result of a function.
pub(crate) const RESULT_END: &str = "\n</tool_output>";

/// What the schema of a function says about its arguments.
fn properties<'a>(
    functions: impl IntoIterator<Item = &'a Function>,
    name: &str,
) -> Option<&'a OrderedJson> {
    let function = functions.into_iter().find(|function| function.name == name);
    function?.parameters.get("properties")
}

/// Read the body of a call to a function as the JSON object of its arguments and count them.
pub fn read_arguments<'a>(
    functions: impl IntoIterator<Item = &'a Function>,
    name: &str,
    body: &str,
) -> Option<(String, usize)> {
    let (_, rest) = body.split_once("<atem:invoke name=\"")?;
    let (_, rest) = rest.split_once("\">")?;
    let (rest, _) = rest.rsplit_once("</atem:invoke>")?;
    let parameters = rest.trim();
    if parameters.is_empty() {
        return Some((String::from("{}"), 0));
    }
    let properties = properties(functions, name);
    let mut arguments = String::new();
    for parameter in parameters
        .strip_prefix("<atem:parameter name=\"")?
        .strip_suffix("</atem:parameter>")?
        .split("</atem:parameter>\n<atem:parameter name=\"")
    {
        let (key, value) = parameter.split_once("\">")?;
        arguments.push_str(if arguments.is_empty() { "{" } else { ", " });
        render_string(key, &mut arguments);
        arguments.push_str(": ");
        let schema = properties.and_then(|properties| properties.get(key));
        if is_json(value, schema) {
            arguments.push_str(value);
        } else {
            render_string(value, &mut arguments);
        }
    }
    arguments.push('}');
    // The client sends the call back, and repeated names would be refused then.
    match OrderedJson::parse(&arguments) {
        Ok(OrderedJson::Object(pairs)) => Some((arguments, pairs.len())),
        _ => None,
    }
}

/// The model writes strings without quotes, so only the schema tells the
/// number 7 from the text "7".
fn is_json(value: &str, schema: Option<&OrderedJson>) -> bool {
    let kind = match OrderedJson::parse(value) {
        Ok(OrderedJson::Null) => "null",
        Ok(OrderedJson::Bool(_)) => "boolean",
        Ok(OrderedJson::Number(_)) => "number",
        Ok(OrderedJson::Array(_)) => "array",
        Ok(OrderedJson::Object(_)) => "object",
        Ok(OrderedJson::String(_)) | Err(_) => return false,
    };
    schema.is_none_or(|schema| allows(schema, kind))
}

fn allows(schema: &OrderedJson, kind: &str) -> bool {
    let is_kind = |name: &OrderedJson| match name {
        OrderedJson::String(name) => name == kind || (name == "integer" && kind == "number"),
        _ => false,
    };
    let options = schema.get("anyOf").or_else(|| schema.get("oneOf"));
    match (schema.get("type"), options) {
        (Some(OrderedJson::Array(names)), _) => names.iter().any(is_kind),
        (Some(name), _) => is_kind(name),
        (None, Some(OrderedJson::Array(options))) => {
            options.iter().any(|option| allows(option, kind))
        }
        _ => true,
    }
}

#[cfg(test)]
fn functions() -> [Function; 2] {
    let schema = r#"{"type":"object","properties":{
        "path":{"type":"string"},
        "text":{"type":"string"},
        "count":{"type":"integer","default":0},
        "ratio":{"type":"number"},
        "all":{"type":"boolean","default":false},
        "tags":{"type":"array"},
        "owner":{"type":["string","null"]},
        "group":{"type":["string","null"]},
        "note":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "limit":{"anyOf":[{"type":"integer"},{"type":"null"}]}
    }}"#;
    let Ok(OrderedJson::Object(parameters)) = OrderedJson::parse(schema) else {
        panic!("the schema is an object");
    };
    [
        Function::new("now", "", Vec::new()),
        Function::new("edit", "", parameters),
    ]
}

#[cfg(test)]
fn arguments(body: &str) -> Option<String> {
    let (arguments, _) = read_arguments(&functions(), "edit", body)?;
    Some(arguments)
}

/// A client sends the call back, and its text must match the reply in the cache.
#[test]
fn arguments_have_the_declared_types_and_render_as_the_same_text() {
    let body = r#"<atem:function_calls>
<atem:invoke name="edit">
<atem:parameter name="path">007</atem:parameter>
<atem:parameter name="text"> "a" <b>

c </atem:parameter>
<atem:parameter name="count">7</atem:parameter>
<atem:parameter name="ratio">0.5</atem:parameter>
<atem:parameter name="all">true</atem:parameter>
<atem:parameter name="tags">["a", {"b": 1}]</atem:parameter>
<atem:parameter name="owner">null</atem:parameter>
<atem:parameter name="group">12</atem:parameter>
<atem:parameter name="note">12</atem:parameter>
<atem:parameter name="limit">12</atem:parameter>
<atem:parameter name="undeclared">12</atem:parameter>
</atem:invoke>
</atem:function_calls>"#;
    let arguments = arguments(body).unwrap();
    assert_eq!(
        arguments,
        r#"{"path": "007", "text": " \"a\" <b>\n\nc ", "count": 7, "ratio": 0.5, "all": true, "tags": ["a", {"b": 1}], "owner": null, "group": "12", "note": "12", "limit": 12, "undeclared": 12}"#
    );
    assert_eq!(
        render_call(&ToolCall::new("edit", &arguments).unwrap(), &functions()),
        body
    );
}

/// Claude Code adds the defaults that the model left out.
#[test]
fn a_default_that_the_client_added_is_left_out() {
    let render = |id: &str, arguments: &str| {
        let call = ToolCall::new("edit", arguments).unwrap().with_id(id);
        render_call(&call, &functions())
    };
    let written = render("call_5_1_1", r#"{"path": "a"}"#);
    let (added, other) = (
        r#"{"all": false, "path": "a"}"#,
        r#"{"all": true, "path": "a"}"#,
    );
    assert_eq!(render("call_5_1_1", added), written);
    assert_ne!(render("call_5_1_1", other), written);
    assert_ne!(render("call_5_1_2", added), written);
    assert_ne!(render("toolu_5a", added), written);
    let one_of_two = r#"{"all": false, "path": "a", "count": 0}"#;
    assert!(render("call_5_1_2", one_of_two).contains("name=\"all\""));
}

#[test]
fn values_that_do_not_fit_the_declared_type_stay_text() {
    let call = |key: &str, value: &str| {
        arguments(&format!(
            "<atem:function_calls>\n<atem:invoke name=\"edit\">\n<atem:parameter name=\"{key}\">{value}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        ))
        .unwrap()
    };
    assert_eq!(call("count", "many"), r#"{"count": "many"}"#);
    assert_eq!(call("all", "1"), r#"{"all": "1"}"#);
    assert_eq!(call("undeclared", "\"a\""), r#"{"undeclared": "\"a\""}"#);
    assert_eq!(
        call("text", "a</atem:parameter> b"),
        r#"{"text": "a</atem:parameter> b"}"#
    );
}

#[test]
fn only_a_complete_call_has_arguments() {
    let call = "<atem:function_calls>\n<atem:invoke name=\"edit\">\n</atem:invoke>\n</atem:function_calls>";
    assert_eq!(arguments(call).unwrap(), "{}");
    assert_eq!(arguments("The file is empty."), None);
    assert_eq!(
        arguments(
            "<atem:function_calls>\n<atem:invoke name=\"edit\">\n<atem:parameter name=\"path\">a"
        ),
        None
    );
}

#[test]
fn a_call_that_repeats_a_parameter_has_no_arguments() {
    let call = r#"<atem:function_calls>
<atem:invoke name="edit">
<atem:parameter name="path">a</atem:parameter>
<atem:parameter name="path">b</atem:parameter>
</atem:invoke>
</atem:function_calls>"#;
    assert_eq!(arguments(call), None);
}
