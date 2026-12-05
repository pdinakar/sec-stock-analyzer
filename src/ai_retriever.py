import logging

logger = logging.getLogger(__name__)


class AiRetriever:
    """
    Factory for creating different retrieval strategies
    from a vector database.

    Basic retrievers such as similarity, MMR, and threshold
    retrieval do not require an LLM.

    LLM-based retrievers such as MultiQuery and SelfQuery
    should be implemented separately because they require
    additional configuration.
    """

    def __init__(self, vector_db):
        if vector_db is None:
            raise ValueError(
                "vector_db cannot be None."
            )

        self.vector_db = vector_db

    # -----------------------------------------------------------------
    # Similarity Retrieval
    # -----------------------------------------------------------------

    def similarity(self, k=4):
        """
        Retrieve the k most similar documents.

        This is the standard semantic similarity retriever.
        """

        if k <= 0:
            raise ValueError(
                "k must be greater than zero."
            )

        logger.info(
            "Creating similarity retriever: k=%d",
            k
        )

        return self.vector_db.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": k
            },
        )

    # -----------------------------------------------------------------
    # MMR Retrieval
    # -----------------------------------------------------------------

    def mmr(self, k=4, fetch_k=20, lambda_mult=0.5, filter=None,):
        """
        Maximum Marginal Relevance retrieval.

        filter:
            Optional Chroma metadata filter, e.g.
            {"ticker": "TGT"}
        """

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if fetch_k < k:
            raise ValueError("fetch_k must be >= k.")

        if not 0 <= lambda_mult <= 1:
            raise ValueError("lambda_mult must be between 0 and 1.")

        search_kwargs = {
            "k": k,
            "fetch_k": fetch_k,
            "lambda_mult": lambda_mult,
        }

        if filter:
            search_kwargs["filter"] = filter

        logger.info(
            "Creating MMR retriever: k=%d, fetch_k=%d, lambda=%s, filter=%s",
            k,
            fetch_k,
            lambda_mult,
            filter,
        )

        return self.vector_db.as_retriever(
            search_type="mmr",
            search_kwargs=search_kwargs,
        )

    # -----------------------------------------------------------------
    # Similarity Threshold
    # -----------------------------------------------------------------

    def similarity_threshold(
        self,
        threshold=0.4,
        k=4,
    ):
        """
        Return documents only when their similarity
        score satisfies the configured threshold.

        NOTE:
        The threshold is embedding/vector-store dependent.
        It should be calibrated using evaluation data rather
        than treated as a universal value.
        """

        if not 0 <= threshold <= 1:
            raise ValueError(
                "threshold must be between 0 and 1."
            )

        logger.info(
            "Creating threshold retriever: threshold=%s, k=%d",
            threshold,
            k,
        )

        return self.vector_db.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "score_threshold": threshold,
                "k": k,
            },
        )

    # -----------------------------------------------------------------
    # Convenience Method
    # -----------------------------------------------------------------

    def default(self, k=4):
        """
        Default semantic similarity retriever.
        """

        return self.similarity(k=k)