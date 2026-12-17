# Offline email review

Run `python run.py sample.eml` with Python 3.11 and an exported message you are authorized to review. Multiple files produce one JSON line each, in order. No external dependencies, mailbox credentials, message uploads or URL requests are needed. The output omits message content and addresses.

A review flag identifies explainable indicators for manual inspection. A clear result cannot certify a message as safe. This tool does not verify SPF or DKIM, unpack attachments, or provide a trained classifier. Gmail, model and Kafka scaffolding is outside this offline path.

Run `python -m unittest discover -s tests -p test_offline.py`.