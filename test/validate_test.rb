# frozen_string_literal: true

require "test_helper"

class ValidateTest < Test::Unit::TestCase
  sub_test_case ".one_of!" do
    test "returns the value unchanged when it is in the list" do
      assert_equal(:b, Spwf::Validate.one_of!(:b, %i[a b c], name: "letter"))
    end

    test "raises ArgumentError naming both the value and the list when it is not" do
      error = assert_raise(ArgumentError) { Spwf::Validate.one_of!(:d, %i[a b c], name: "letter") }
      assert_equal("letter must be one of [:a, :b, :c] (got :d)", error.message)
    end
  end
end
