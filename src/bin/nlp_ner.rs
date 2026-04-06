use scivex::nlp::ner::{RuleBasedNer, EntityType};

fn main() {
    println!("=== Named Entity Recognition ===\n");

    let mut ner = RuleBasedNer::new();

    // Add known entities
    ner.add_entity(EntityType::Person, "Albert Einstein");
    ner.add_entity(EntityType::Person, "Marie Curie");
    ner.add_entity(EntityType::Person, "Isaac Newton");
    ner.add_entity(EntityType::Organization, "NASA");
    ner.add_entity(EntityType::Organization, "MIT");
    ner.add_entity(EntityType::Organization, "Google");
    ner.add_entity(EntityType::Location, "Paris");
    ner.add_entity(EntityType::Location, "Tokyo");
    ner.add_entity(EntityType::Location, "New York");

    let sentences = vec![
        vec!["Albert", "Einstein", "worked", "at", "MIT"],
        vec!["Marie", "Curie", "was", "born", "in", "Paris"],
        vec!["NASA", "launched", "a", "satellite", "from", "New", "York"],
        vec!["Google", "opened", "an", "office", "in", "Tokyo"],
    ];

    for tokens in &sentences {
        let text = tokens.join(" ");
        let entities = ner.recognize(tokens);
        println!("\"{}\"", text);
        if entities.is_empty() {
            println!("  No entities found");
        } else {
            for entity in &entities {
                println!("  [{:?}] \"{}\" (pos {}..{})",
                    entity.entity_type, entity.text, entity.start, entity.end);
            }
        }
        println!();
    }
}
