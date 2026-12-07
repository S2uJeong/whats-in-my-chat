from app.domain import Role


def suggest_roles(names: list[str], known_me: set[str], previous: dict[str, Role]) -> dict[str, Role]:
    out = {}
    for n in names:
        if n in previous:
            out[n] = previous[n]
        elif n in known_me:
            out[n] = Role.ME
        else:
            out[n] = Role.FRIEND
    return out
