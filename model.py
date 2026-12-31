from pandas import DataFrame
from processing import load_data, df_to_long_format


class Model:
    """
    A class for modeling Bayesian inference over a set of interviews.
    """

    def __init__(self, df=None, file_path=None):
        if (df is None) and (file_path is None):
            raise Exception("Provide a dataframe or a file path to create model.")
        if df is not None:
            init_df = df
        else:
            init_df = load_data(file_path)
        self.df = df_to_long_format(init_df)
        self.cs = sorted(self.df["CS"].unique())
        self.vps = sorted(self.df["VP"].unique())
        self.interview_count = len(self.df["Interview"].unique())

        self.outputs = []

    def trim_to_interview_count(self, interview_count: int):
        """
        Return a trimmed copy of the long-format DataFrame to include only interviews up to a specified interview count.
        """

        df_trimmed = self.df[self.df["Interview"] <= interview_count]
        return df_trimmed

    def censor_implicit_rejection(self, df: DataFrame, column_name: str):
        """
        Drop rows with NaN in the VP_score column.

        Used to remove implicit rejections, which are noise to explicit signals.
        """

        return df.dropna(subset=[column_name])

    def update_beliefs(self, interview_count, censoring, a_prior, b_prior):
        """
        Update beliefs up to a specified interview count.

        Censoring addresses noise caused by implicit rejections of a VP.
        """

        if interview_count is not None:
            interview_count = interview_count
        else:
            interview_count = self.interview_count
        df_n = self.trim_to_interview_count(interview_count)

        updated_beliefs = {}
        sample_size = {}
        updated_priors = {}
        for cs in self.cs:
            cs_tests = df_n[(df_n["CS"] == cs) & (df_n["CS_score"] == 1)]
            updated_beliefs[cs] = {}
            sample_size[cs] = {}
            updated_priors[cs] = {}
            for vp in self.vps:
                vp_data = cs_tests[cs_tests["VP"] == vp].copy()
                if censoring:
                    vp_data = self.censor_implicit_rejection(vp_data, "VP_score")
                else:
                    vp_data["VP_score"] = vp_data["VP_score"].fillna(0)
                result = self.compute_p_vp_cs(vp_data, a_prior, b_prior)
                updated_beliefs[cs][vp] = result["probability"]
                updated_priors[cs][vp] = {"a": result["a_post"], "b": result["b_post"]}
                sample_size[cs][vp] = result["observations"]
        return updated_beliefs, sample_size, updated_priors

    def compute_p_vp_cs(self, df: DataFrame, a_prior, b_prior):
        """
        Determine P(VP|CS) - probability that a VP fulfills an unmet need,
        given that the CS has an unmet need.

        Input is DataFrame interview rows where CS = 1 and VP is 0/1.
        """

        observations = len(df)
        successes = df["VP_score"].sum()
        a_post = a_prior + successes
        b_post = b_prior + (observations - successes)
        probability = (a_post) / (a_post + b_post)

        result = {
            "probability": probability,
            "observations": observations,
            "a_post": a_post,
            "b_post": b_post,
        }
        return result

    def run_inference(
        self,
        interview_count=None,
        censoring=False,
        a_prior=1,
        b_prior=1,
    ):
        """
        Run Bayesian inference over a set of interviews.
        """

        updated_beliefs, sample_size, updated_priors = self.update_beliefs(
            interview_count, censoring, a_prior, b_prior
        )

        params = {
            "prior_alpha": a_prior,
            "prior_beta": b_prior,
            "updated_priors": updated_priors,
            "interview_count": interview_count,
            "censoring": censoring,
            "updated_beliefs": updated_beliefs,
            "sample_size": sample_size,
        }
        self.outputs.append(params)

        return len(self.outputs) - 1
