import json
import boto3

# Client for Amazon Comprehend, created once and reused across warm invocations
comprehend = boto3.client("comprehend")


def lambda_handler(event, context):
    """Run Named Entity Recognition on the English text passed in event["text"]."""
    text = event.get("text", "")

    # Reject empty input instead of sending an empty request to Comprehend
    if not text:
        return {"statusCode": 400, "body": {"error": "No 'text' provided in event"}}

    # Managed NER: Comprehend's pre-trained entity model for English
    response = comprehend.detect_entities(Text=text, LanguageCode="en")

    # Keep only the fields that matter: entity text, entity type and confidence
    entities = [
        {"Text": e["Text"], "Type": e["Type"], "Score": round(e["Score"], 4)}
        for e in response["Entities"]
    ]

    result = {"input_text": text, "entity_count": len(entities), "entities": entities}

    # Print to CloudWatch Logs and return to the caller
    print(json.dumps(result, indent=2))

    return {"statusCode": 200, "body": result}
