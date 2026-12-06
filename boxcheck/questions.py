"""The two defect predicates shared by box audits."""

BOX_QUESTIONS = {
    "identity": (
        "Does the outlined box fail to identify an instance of the proposed class? "
        "Answer yes if it marks background, labels a different class, or mainly encloses a different object. "
        "Answer no if the outlined box clearly points to an instance of the proposed class, "
        "even when the box is too tight, too loose, or slightly shifted. "
        "Use the proposed class and its definition to assess the object inside the outline."
    ),
    "fit": (
        "Does the outlined box substantially misfit the visible extent of the main object it points to? "
        "Answer yes if the outline cuts off a substantial visible part, is noticeably shifted, "
        "or includes substantial unnecessary space. Accept minor edge differences. "
        "Judge geometry independently of the proposed class. If there is no identifiable object to assess, "
        "answer no for this geometry question. Do not infer occluded or out-of-frame parts."
    ),
}
