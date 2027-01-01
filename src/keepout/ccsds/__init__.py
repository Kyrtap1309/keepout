"""What the CCSDS message formats share: keyword values, KVN lines and XML.

The CDM (:mod:`keepout.cdm`) and OMM (:mod:`keepout.omm`) readers and
writers are built on them:

- :mod:`~keepout.ccsds.message`: a message family and its errors, and the
  values its readers find, with their place;
- :mod:`~keepout.ccsds.keywords`: the type and unit of a keyword's value;
- :mod:`~keepout.ccsds.epochs`: UTC epochs;
- :mod:`~keepout.ccsds.kvn`: ``KEYWORD = value [unit]`` lines;
- :mod:`~keepout.ccsds.xml`: NDM/XML documents;
- :mod:`~keepout.ccsds.files`: message files, gzip-compressed or not.
"""

from keepout.ccsds import epochs, files, keywords, kvn, message, xml

__all__ = ["epochs", "files", "keywords", "kvn", "message", "xml"]
