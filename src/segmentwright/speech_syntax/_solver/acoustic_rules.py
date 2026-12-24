def install(mode, lay, sound, boot, diag):
    from . import overlap_guard as clear28
    from . import retain as retain28
    from . import retain_groups as pack28

    if mode == "stack":
        clear28.install("clear", lay, sound, boot, diag)
    pack28.install("pack", lay, sound, boot, diag)
    retain28.install("retain", lay, sound, boot, diag)
