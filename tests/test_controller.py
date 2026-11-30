import torch

from hilda.controller import CONTROLLERS, DAController, MapController
from hilda.types import Protocol, TagEvent

CHUNKS = {1: (10, 20), 2: (20, 30), 3: (30, 40)}
PAGES = {1: (50, 60), 2: (60, 70)}
TOTAL = 90


def visible(controller):
    mask = controller.get_mask(TOTAL)
    spans = {**{f'c{i}': s for i, s in CHUNKS.items()}, **{f'p{i}': s for i, s in PAGES.items()}}
    scaffold = torch.ones(TOTAL, dtype=torch.bool)
    shown = set()
    for name, (start, end) in spans.items():
        scaffold[start:end] = False
        assert mask[start:end].all() or not mask[start:end].any(), f'{name} is partially visible'
        if mask[start:end].all():
            shown.add(name)
    assert mask[scaffold].all(), 'instructions, map, question and response must stay visible'
    return shown


def hier():
    return MapController(CHUNKS, PAGES)


def test_map_starts_with_only_the_map_visible():
    c = hier()
    assert visible(c) == set()
    assert c.mode == 'local'


def test_route_shows_one_page_and_focus_shows_chunks():
    c = hier()
    c.step('<route page="2">')
    assert visible(c) == {'p2'}
    assert c.mode == 'route'

    c.step('<focus magic_chunks="1,3">')
    assert visible(c) == {'c1', 'c3'}
    assert c.mode == 'focus'

    c.step('</focus>')
    assert visible(c) == {'p2'}

    c.step('</route>')
    assert visible(c) == set()


def test_a_focus_with_reach_also_shows_the_chunks_next_to_the_named_ones():
    c = MapController(CHUNKS, PAGES, reach=1)
    c.step('<focus magic_chunks="1">')
    assert visible(c) == {'c1', 'c2'}
    assert c.mode == 'focus'

    c.step('<focus magic_chunks="2">')
    assert visible(c) == {'c1', 'c2', 'c3'}
    assert c.events[-1].ids == (2,)

    c.step('<focus magic_chunks="9">')
    assert visible(c) == set()


def test_local_hides_everything_and_global_shows_everything():
    c = hier()
    c.step('<focus magic_chunks="2"><local>')
    assert visible(c) == set()
    assert c.mode == 'local'
    c.step('</local></focus><global>')
    assert visible(c) == {'c1', 'c2', 'c3', 'p1', 'p2'}
    assert c.mode == 'global'


def test_page_numbers_and_chunk_ids_never_collide():
    c = hier()
    c.step('<route page="1">')
    c.step('<focus magic_chunks="1">')
    assert visible(c) == {'c1'}
    c.step('</focus><route page="3">')
    assert visible(c) == set()


def test_tag_events_record_written_and_invalid_ids():
    c = hier()
    c.step('<route page="2">')
    c.step('x')
    c.step('<focus magic_chunks="3, 7">')
    c.step('</focus>')
    c.step('<route 5>')

    assert c.events == [
        TagEvent(0, 'route', False, (2,), ()),
        TagEvent(2, 'focus', False, (3, 7), (7,)),
        TagEvent(3, 'focus', True),
        TagEvent(4, 'route', False, (5,), (5,)),
    ]


def test_flat_layout_has_no_pages_and_ignores_route():
    c = MapController(CHUNKS, {})
    c.step('<route page="1">')
    assert c.events == []
    assert c.get_mask(TOTAL)[50:70].all()
    c.step('<focus magic_chunks="2">')
    assert c.get_mask(TOTAL)[20:30].all() and not c.get_mask(TOTAL)[10:20].any()


def test_da_starts_global_and_follows_the_paper_protocol():
    c = DAController(CHUNKS)
    assert c.mode == 'global' and c.get_mask(TOTAL).all()
    c.step('<focus magic_chunks="2, 9">')
    assert c.mode == 'focus'
    mask = c.get_mask(TOTAL)
    assert mask[20:30].all() and not mask[10:20].any() and not mask[30:40].any()
    c.step('<local>')
    assert not c.get_mask(TOTAL)[10:40].any()
    assert c.events[0] == TagEvent(0, 'focus', False, (2, 9), (9,))


def test_direct_has_no_controller():
    assert CONTROLLERS[Protocol.DIRECT](CHUNKS, {}, 16) is None
