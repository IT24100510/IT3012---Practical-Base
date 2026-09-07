class KnowledgeBase:
    """Knowledge Base and Forward Chaining Inference Engine for Propositional Logic."""

    def __init__(self):
        # Facts stored as a set of unique string identifiers
        self.facts = set()
        # Rules stored as a list of tuples: ([premise_list], "conclusion_string")
        self.rules = []

    def tell_fact(self, fact_string: str):
        """Adds a fact string to the Knowledge Base."""
        self.facts.add(fact_string)

    def tell_rule(self, premise_list: list, conclusion_string: str):
        """Adds a Horn Clause rule (premises => conclusion) to the Knowledge Base."""
        self.rules.append((premise_list, conclusion_string))

    def clear_facts(self):
        """Empties the facts set to reset state for new tile percept evaluation."""
        self.facts.clear()

    def forward_chain(self):
        """Data-driven Forward Chaining algorithm implementing Modus Ponens."""
        new_facts_added = True

        while new_facts_added:
            new_facts_added = False

            for premises, conclusion in self.rules:
                if conclusion not in self.facts:
                    # Modus Ponens Check: If all premises exist in facts
                    if all(p in self.facts for p in premises):
                        self.facts.add(conclusion)
                        new_facts_added = True