//! Regression for long OpenCode sessions on Muse Glimmer 1.5 failing with HTTP 400 "template execution exceeded step
//! limit (2000000)". The Muse Glimmer chat template finds a tool result's name, when the message has none, by scanning
//! every message's tool calls - once per tool result, so a session's render cost is quadratic in its length. The
//! request builder used to pass tool results to the template without `name`, although each one answers a call whose
//! name it knows. These tests pin the fix (every tool result carries its call's name: rendering is linear and the
//! prompt text is unchanged) and keep the failure it fixed reproducible.
use magnitude_chat::request::{
    AssistantTurn, ChatInput, Conversation, Entry, OutputFormat, ToolCall, ToolExchange, ToolResultPart, Tools,
    UserPart,
};
use magnitude_chat::{TemplateBundle, TemplateSelection, TemplateVariant};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// Tool exchanges in one long agent session: past the 2M-step limit when the template scans per tool result.
const EXCHANGES: usize = 1500;

fn glimmer() -> TemplateBundle {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../templates/tests/assets/Muse-Glimmer-1.5-30B.jinja");
    let source = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    TemplateBundle::new(
        vec![TemplateVariant { name: "default".into(), source, provenance: "test".into() }],
        "default".into(),
        BTreeMap::new(),
    )
    .unwrap()
}

fn agent_session(exchanges: usize) -> ChatInput {
    let mut entries = vec![Entry::User(vec![UserPart::Text("Run the checks.".into())])];
    for i in 0..exchanges {
        let mut arguments = Map::new();
        arguments.insert("command".into(), json!(format!("echo {i}")));
        entries.push(Entry::Assistant(AssistantTurn {
            reasoning: None,
            text: None,
            tool_calls: vec![ToolExchange {
                call: ToolCall { id: format!("call_{i}"), name: "bash".into(), arguments },
                result: vec![ToolResultPart::Text(i.to_string())],
            }],
        }));
    }
    entries.push(Entry::User(vec![UserPart::Text("Say OK.".into())]));
    ChatInput {
        conversation: Conversation::new(Some("You are a coding agent.".into()), entries).unwrap(),
        tools: Tools::none(),
        reasoning: Default::default(),
        output: OutputFormat::Text,
        template_arguments: Map::new(),
    }
}

fn tool_messages(messages: &[Value]) -> Vec<&Value> {
    messages.iter().filter(|m| m["role"] == "tool").collect()
}

#[test]
fn every_tool_result_carries_its_calls_name() {
    let rendered = agent_session(3).render(0, None).unwrap();
    let tools = tool_messages(&rendered.request.messages);
    assert_eq!(tools.len(), 3);
    for (i, message) in tools.iter().enumerate() {
        assert_eq!(message["tool_call_id"], json!(format!("call_{i}")));
        assert_eq!(message["name"], json!("bash"), "tool result {i} must carry its call's name: {message}");
    }
}

/// The fix: a 1500-exchange session renders through the real Muse Glimmer 1.5 template within the default limit.
#[test]
fn a_long_agent_session_renders_through_the_muse_glimmer_template() {
    let rendered = agent_session(EXCHANGES).render(0, None).unwrap();
    let prompt = glimmer()
        .render_prompt(&rendered.request, &TemplateSelection::default())
        .unwrap_or_else(|error| panic!("{EXCHANGES} named tool results must render: {error}"));
    assert!(prompt.contains(&format!("echo {}", EXCHANGES - 1)));
}

/// What the fix removed, kept reproducible: the same session with the names stripped (the request builder's output
/// before the fix) exceeds the template step limit. Also checks the fix leaves the prompt text unchanged on a short
/// session, so cached prefixes stay valid across it.
#[test]
fn without_names_the_template_scans_quadratically_and_hits_the_step_limit() {
    let bundle = glimmer();
    let strip = |mut request: magnitude_chat::ChatRequest| {
        for message in request.messages.iter_mut().filter(|m| m["role"] == "tool") {
            message.as_object_mut().unwrap().remove("name");
        }
        request
    };
    let short = agent_session(5).render(0, None).unwrap().request;
    let named = bundle.render_prompt(&short, &TemplateSelection::default()).unwrap();
    let unnamed = bundle.render_prompt(&strip(short), &TemplateSelection::default()).unwrap();
    assert_eq!(named, unnamed, "the name only spares the template its scan: same prompt text");

    let long = strip(agent_session(EXCHANGES).render(0, None).unwrap().request);
    let error = bundle
        .render_prompt(&long, &TemplateSelection::default())
        .expect_err("name-less tool results must exceed the step limit");
    assert!(error.to_string().contains("step limit"), "{error}");
}
