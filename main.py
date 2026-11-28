import os
from agent import build_graph, add_favorite, list_favorites
from app import chat, resume_workflow

# აგენტის აწყობა
graph = build_graph()

# 1. სატესტო დიალოგის გაშვება
cfg_yes = {'configurable': {'thread_id': 'approve-yes-thread'}}
print("\n=== ტესტი 1: რჩეულის წაშლის მოთხოვნა (APPROVAL-ის დადასტურებით) ===")
add_favorite.invoke({'planet_name': 'Kepler-452 b'})
print('სიის მდგომარეობა საწყის ეტაპზე:', list_favorites.invoke({}))

r = chat(graph, 'წაშალე Kepler-452 b ჩემი რჩეულებიდან', cfg_yes)

# შემოწმება გაჩერდა თუ არა დასადასტურებლად
interrupts = r.get('__interrupt__')
if interrupts:
    print(f'\n⚠️ აგენტი გაჩერდა შესათანხმებლად: {interrupts[0].value}')
    print('ვადასტურებთ წაშლას...')
    r = resume_workflow(graph, approve=True, cfg_yes)
    print('საბოლოო სია:', list_favorites.invoke({}))
