from langgraph.types import Command

def handle_interrupt(graph, result, config):
    interrupts = result["__interrupt__"]

    for item in interrupts:
        print("\nInterrupt received:")
        print(item.value)

    human_response = input("\nHuman response: ")

    result = graph.invoke(
        Command(resume=human_response),
        config=config
    )

    return result