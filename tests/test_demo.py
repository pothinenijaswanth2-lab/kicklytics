import demo


def test_demo_shows_every_scripted_kick_and_both_kinds_of_note():
    cards = [card for view, card in demo.play() if card]
    assert [(c['kind'], c['leg']) for c in cards] == [k[:2] for k in demo.KICKS]
    said = ' '.join(n for c in cards for n in c['notes'])
    assert 'Slower coming back' in said and 'nearly straight' in said
