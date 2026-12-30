//! The documentation, which the server shows itself: as pages for a browser and as text for programs.

use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd, html};

const API: &str = include_str!("../README.md");
const RULES: &str = include_str!("../../RULES.md");

const STYLE: &str = "\
:root { color-scheme: light dark; --line: light-dark(#d8d8d2, #44443f); --code: light-dark(#f3f3ee, #2a2a27); }
body { max-width: 46rem; margin: 2rem auto 4rem; padding: 0 1rem; font: 1rem/1.6 system-ui, sans-serif; }
h1, h2, h3 { line-height: 1.25; margin: 2.2rem 0 .8rem; }
h2 { border-bottom: 1px solid var(--line); padding-bottom: .3rem; }
code { font: .9em ui-monospace, Consolas, monospace; background: var(--code); border-radius: 4px; padding: .1em .3em; }
pre { background: var(--code); border-radius: 6px; padding: .8rem 1rem; overflow-x: auto; }
pre code { background: none; padding: 0; }
table { display: block; overflow-x: auto; border-collapse: collapse; }
th, td { border: 1px solid var(--line); padding: .4rem .6rem; text-align: left; vertical-align: top; }";

/// The kind of content and the text at this path, if there is any. The examples in it name the
/// address of this server.
pub fn page(path: &str, address: &str) -> Option<(&'static str, String)> {
    let (text, as_text) = match path.trim_end_matches('/') {
        "/docs" => (API, false),
        "/docs.md" => (API, true),
        "/rules" => (RULES, false),
        "/rules.md" => (RULES, true),
        _ => return None,
    };
    let text = text.replace("127.0.0.1:8000", address);
    Some(if as_text {
        ("text/markdown; charset=utf-8", text.replace("../RULES.md", "/rules.md"))
    } else {
        ("text/html; charset=utf-8", as_html(&text.replace("../RULES.md", "/rules")))
    })
}

fn as_html(text: &str) -> String {
    let mut events: Vec<Event> = Parser::new_ext(text, Options::ENABLE_TABLES).collect();
    // The links to the headings need names.
    for i in 0..events.len() {
        if !matches!(events[i], Event::Start(Tag::Heading { .. })) {
            continue;
        }
        let inside =
            events[i..].iter().take_while(|e| !matches!(e, Event::End(TagEnd::Heading(_))));
        let words = inside.filter_map(|event| match event {
            Event::Text(text) | Event::Code(text) => Some(&**text),
            _ => None,
        });
        let name = anchor(&words.collect::<String>());
        if let Event::Start(Tag::Heading { id, .. }) = &mut events[i] {
            *id = Some(name.into());
        }
    }
    let title = text.lines().next().unwrap_or_default().trim_start_matches("# ");
    let mut body = String::new();
    html::push_html(&mut body, events.into_iter());
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width\">\n<title>{title}</title>\n\
         <style>\n{STYLE}\n</style>\n{body}</html>\n"
    )
}

/// The name that GitHub gives a heading, so that the same links work in both places.
fn anchor(heading: &str) -> String {
    let kept = heading.chars().filter(|c| c.is_alphanumeric() || " -_".contains(*c));
    kept.collect::<String>().to_lowercase().replace(' ', "-")
}
