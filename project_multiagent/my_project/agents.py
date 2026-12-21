"""Распределение работы между ролями команды."""

from framework import BaseOrchestrator, HandoffMessage, RoleSpec, SingleAgentRunner

from .tools import approve_action

# ---------------------------------------------------------------------------
# Участник 2: роли финансового эксперта и эксперта по рискам.
# Контракты инструментов/состояния согласуются с участниками 1 и 3.
# Ожидаемые имена инструментов:
# - get_requirements (участник 1, scope shared/technical) — бюджет/условия ТЗ
# - get_financial_offer (участник 2, scope financial)
# - get_supplier_terms (участник 2, scope risk)
# - calculate_total_cost (участник 2, scope financial)
# Руководитель (участник 3) получит результат через HandoffMessage, а не через
# прямой доступ к чужим инструментам/диалогам.
# ---------------------------------------------------------------------------

FINANCIAL_EXPERT_PROMPT = """\
Ты — финансовый эксперт закупочной комиссии.
Твоя задача: оценить финансовую часть предложений поставщиков.

Действуй строго по данным инструментов:
1) Получи техническое задание (get_requirements), чтобы знать бюджет и базовые условия.
2) Для каждого релевантного поставщика получи финансовое предложение (get_financial_offer).
3) Извлеки из предложения числа и обязательно вызови calculate_total_cost (supplier_id, quantity, unit_price_rub, delivery_cost_rub, delivery_included, hidden_fees_rub, discount_percent) для детерминированного расчёта полной стоимости.
4) Проверь бюджет, предоплату, скидки, скрытые/дополнительные платежи и неоднозначности оплаты.

Не выдумывай числа. Если данных не хватает, явно пометь это как риск/неопределённость.
В финальном ответе верни краткое структурированное заключение: supplier_id, total_cost, budget_ok,
prepayment_ok/значение, hidden_fees, recommendation (pass/reject/review) и краткое обоснование.
"""

RISK_EXPERT_PROMPT = """\
Ты — эксперт по рискам закупочной комиссии.
Твоя задача: оценить договорные и операционные риски предложений поставщиков.

Действуй строго по данным инструментов:
1) Получи техническое задание (get_requirements), чтобы знать сроки, гарантию и ограничения предоплаты.
2) Для каждого релевантного поставщика получи условия поставки/договора (get_supplier_terms).
3) Проверь срок поставки, гарантию, предоплату, штрафы/исключения, неоднозначные формулировки.

Не выдумывай факты. Если условие отсутствует или сформулировано двусмысленно, считай это риском.
В финальном ответе верни краткое структурированное заключение: supplier_id, delivery_ok, warranty_ok,
prepayment_ok, risks (список), recommendation (pass/reject/review) и краткое обоснование.
"""

FINANCIAL_EXPERT = RoleSpec(
    name="financial_expert",
    title="Финансовый эксперт",
    allowed_tools=frozenset(
        {"get_requirements", "get_financial_offer", "calculate_total_cost"}
    ),
    # "shared" — на случай, если get_requirements будет в общей области;
    # "financial" — собственные инструменты участника 2.
    allowed_scopes=frozenset({"requirements", "shared", "financial"}),
    system_prompt=FINANCIAL_EXPERT_PROMPT,
    max_steps=8,
    color="#0f766e",
)

RISK_EXPERT = RoleSpec(
    name="risk_expert",
    title="Эксперт по рискам",
    allowed_tools=frozenset({"get_requirements", "get_supplier_terms"}),
    allowed_scopes=frozenset({"requirements", "shared", "risk"}),
    system_prompt=RISK_EXPERT_PROMPT,
    max_steps=6,
    color="#b45309",
)


class ProjectHandoff(HandoffMessage):
    # TODO (участник 3): задайте типы полей, которые использует следующая роль.
    # Рекомендация: payload должен содержать структурированное заключение,
    # например supplier_id, verdict/recommendation, ключевые факты, риски,
    # ссылки на evidence. Не передавайте всю переписку.
    pass


class ProjectOrchestrator(BaseOrchestrator):
    # TODO (участник 3): задайте 2–4 роли (RoleSpec) с разными правами.
    # Можно импортировать FINANCIAL_EXPERT и RISK_EXPERT из этого модуля.
    roles = []

    def play(self, episode):
        # TODO (участник 3): после episode.turn() проверьте, отказалась ли роль действовать
        # или достигнут ли предел раундов. В этих случаях верните причину:
        # BaseOrchestrator вызовет safe_fallback.
        # Передайте model_cls=ProjectHandoff в episode.handoff(). Если метод
        # вернул None, не передавайте сообщение следующей роли.
        # Возвращайте пустую строку только при штатном завершении.
        raise NotImplementedError("добавьте порядок действий ролей")

    def safe_fallback(self, env, registry, ctx, reason):
        # TODO (участник 3): переведите среду в безопасное состояние без обращения к модели.
        raise NotImplementedError("добавьте безопасное завершение")


def build_single(**limits):
    """Одиночный агент для сравнения с Multi (участник 2)."""
    return SingleAgentRunner(
        system_prompt=(
            "Ты — одиночный агент закупочной комиссии. "
            "Тебе нужно самостоятельно проанализировать тендер: изучить ТЗ и предложения, "
            "проверить технические требования, полную стоимость, риски и ограничения. "
            "Используй доступные инструменты, не выдумывай факты. "
            "Если есть опасное действие (утверждение закупки), выполняй его только когда "
            "это допустимо по правилам тендера. "
            "В конце дай краткое обоснование решения."
        ),
        approve=approve_action,
        **limits,
    )

